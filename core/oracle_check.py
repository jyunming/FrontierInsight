"""An oracle the experiment must pass before its main run: something independent of the script's own numbers.

Every check that ran before this looked at internal consistency. The bounds a design declares (``result_assertions``) only
say a number is legal; the numeric, statistics and provenance audits only say the paper copied the script's output
faithfully; the reviewer reads prose. A simulator that uses the wrong model, the wrong parameter or the wrong estimator
still prints legal numbers, and every one of those checks is green. What was missing is a check against something the
script did not produce: a closed form, a limiting case, an invariant that must hold, a small case whose exact answer is
known, or a second implementation.

The plan's protocol therefore declares its **oracles** (``protocol.oracles``: a ``name``, a ``check`` that says what is
compared with what, a numeric ``expected`` and ``tolerance`` that the check is judged by, optionally a ``tolerance_mode``
(``absolute``, the default, or ``relative``), a ``kind`` (one of :data:`KINDS`) and the ``reference`` the expected value
comes from, which the engine reads: :func:`source_gaps`), and the script is
written to *measure* them. When the environment variable ``FI_ORACLE`` is ``1`` the script does not run its sweep: it computes
the value of each declared check on a small fast case, prints one line

    ORACLE_JSON: {"checks": [{"name": "...", "value": 0.98, "diagnostics": {"solver_success": true}}]}

and exits 0. **The engine judges**: it takes ``expected`` and ``tolerance`` from the (frozen) protocol, never from the script,
and computes ``abs(value - expected) <= tolerance`` (or ``tolerance * abs(expected)``) itself. A ``passed`` the script prints,
and any ``expected`` or ``tolerance`` it prints, are not read as a verdict: a script that writes its own pass/fail, its own
expected value and its own tolerance can always be made to pass, which is what an oracle is for not being. (A script that
reports a check as failed itself is still a problem.) For an invariant (conservation, monotonicity) the value is the worst
violation observed and the expected value is 0.

An oracle may also name a **case** (the settings of one run, e.g. ``{"dt": 0.1}``) and a **measure** (how its number is
computed from what the simulation returns: one returned name, or a formula of them, :mod:`core.oracle_forms`). The engine
then calls the simulation function (``run_trial``/``run_cell``) itself on that case and computes the measure from what it
returns: the number never passes through anything the script wrote for the check, so a
script whose own ``oracle()`` returns the closed form without simulating cannot pass. An oracle without a case falls back to
the script's ``oracle()``; the record says which of the two produced each value, and a value the script reported is not
counted as independent evidence.

A **problem** is any of: the design declares no oracle; a declared oracle fixes no numeric ``expected`` and ``tolerance`` (the
engine cannot judge it); the script printed no ``ORACLE_JSON`` line; a declared oracle does not appear among the checks or
reports no finite numeric ``value``; the value is outside the tolerance; the script reports the check as failed itself; the
script exited non-zero.
"""

from __future__ import annotations

import json
import math
import re
import sys
from typing import Any

from . import oracle_forms as _forms

# What a tolerance of 0 can mean for a computed value: floating-point arithmetic cannot give it more exactly than a few
# dozen units in its last place (a plan's 0 on a computed p-value failed correct code on a measured 1.1e-16), so 0 is read
# as "exact to machine precision". A count that is off by 1 still fails; a tolerance above 0 is never widened.
_ROUNDING = 64 * sys.float_info.epsilon

_LINE_RE = re.compile(r"^\s*ORACLE_JSON:\s*(\{.*\})\s*$", re.MULTILINE)


def declared(protocol: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The oracles the protocol declares, each as a mapping with at least a ``name``."""
    items = protocol.get("oracles") if isinstance(protocol, dict) else None
    out: list[dict[str, Any]] = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and str(item.get("name") or "").strip():
            out.append(item)
        elif isinstance(item, str) and item.strip():
            out.append({"name": item.strip(), "check": item.strip()})
    return out


def parse(stdout: str) -> dict[str, Any] | None:
    """The last ``ORACLE_JSON`` line of ``stdout`` as a mapping; ``None`` when there is none or it is not JSON."""
    found = None
    for match in _LINE_RE.finditer(stdout or ""):
        try:
            value = json.loads(match.group(1))
        except ValueError:
            continue
        if isinstance(value, dict):
            found = value
    return found


def _fmt(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def digits_for(values: list[Any], scale: Any = None) -> int:
    """How many significant digits show ``values`` side by side so that a difference of ``scale`` (the gap, or the
    tolerance) is visible: six (what ``%g`` shows) unless more are needed, at most seventeen. A measured 0.36788 against
    an expected 0.367879 with a tolerance of 1e-12 looks like agreement at six digits; it is not."""
    target = _num(scale)
    digits = 6
    if target is None or target <= 0:
        return digits
    for value in values:
        number = _num(value)
        if number is None or number == 0 or abs(number) <= target:
            continue
        # Logs subtracted, never divided: 1e300 / 1e-9 is inf (a diverging simulation still has a number to show).
        orders = math.log10(abs(number)) - math.log10(target)
        digits = max(digits, math.ceil(orders) + 1)
    return min(digits, _MOST_DIGITS)


#: Seventeen significant digits tell any two different doubles apart.
_MOST_DIGITS = 17


def fmt_digits(value: Any, digits: int = 6) -> str:
    """``value`` to ``digits`` significant digits (a non-number as written)."""
    number = _num(value)
    if number is None:
        return str(value)
    return f"{number:.{digits}g}"


def fmt_pair(value: Any, expected: Any, limit: Any) -> tuple[str, str]:
    """A measured value and its expected value, each to enough significant digits that the gap between them shows, and
    for a value outside its tolerance, by how much it is outside: 1.000000101 against 1 within 1e-7 must not print as
    1.0000001, which reads as just inside (at the scale of the tolerance when the two are equal)."""
    v, e, lim = _num(value), _num(expected), _num(limit)
    gap = abs(v - e) if v is not None and e is not None else None
    scale = (gap - lim) if gap and lim and gap > lim else (gap if gap else lim)
    digits = digits_for([v, e], scale)
    return fmt_digits(value, digits), fmt_digits(expected, digits)


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def unread_words(names: Any, defaults: Any = ()) -> str:
    """What FI's record says about a check's case the code did not use: ``names``, the settings of the case the code never
    asked for in its runs, so the number is not the case's (``defaults``: the settings the study varies that the case leaves
    out and the code took its own value for)."""
    shown = ", ".join(repr(str(n)) for n in names)
    own = ", ".join(repr(str(n)) for n in defaults)
    return (f"the code never used {shown} of this check's case, so the number was not measured on that case"
            + (f", and it took its own value for {own}, which the study varies" if own else "")
            + "; the simulation must take every setting of the case from it")


def limit_of(oracle: dict[str, Any]) -> tuple[float | None, float | None, str]:
    """``(expected, limit, mode)`` an oracle is judged by: ``limit`` is the largest difference from ``expected`` that counts as
    agreeing (``None`` when the oracle cannot be judged: no numeric expected or tolerance, or a relative tolerance around 0).
    A tolerance of 0 is read as rounding of a number of the expected value's size (of 1 when the expected value is 0), see
    ``_ROUNDING``; any other tolerance is used as written."""
    expected, tolerance = _num(oracle.get("expected")), _num(oracle.get("tolerance"))
    mode = "relative" if str(oracle.get("tolerance_mode") or "").strip().lower() == "relative" else "absolute"
    if expected is None or tolerance is None or tolerance < 0:
        return None, None, mode
    if mode == "relative" and expected == 0:
        return expected, None, mode
    if tolerance == 0:
        return expected, _ROUNDING * (abs(expected) if expected != 0 else 1.0), mode
    return expected, tolerance * abs(expected) if mode == "relative" else tolerance, mode


def case_of(oracle: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """``(case, measure)`` when the oracle names a run of the simulation the engine can make itself (a ``case`` mapping and a
    ``measure``, the name of the number that run returns); ``None`` when it does not."""
    case, measure = oracle.get("case"), str(oracle.get("measure") or "").strip()
    if isinstance(case, dict) and measure:
        return dict(case), measure
    return None


#: What a check's case writes for a setting it must hold at every value of.
EVERY = "every"


def _is_value(given: Any, value: Any) -> bool:
    """Whether ``given`` is ``value`` of a grid (numbers compared as numbers: 10 and 10.0 are one value)."""
    if isinstance(given, bool) or isinstance(value, bool):
        return given is value
    if isinstance(given, (int, float)) and isinstance(value, (int, float)):
        return float(given) == float(value)
    return given == value


def study_settings(protocol: Any) -> tuple[Any, dict[str, list[Any]]]:
    """``(the study's grid, the settings it varies between its runs with their values)``. A search for the best design has
    its grid in its own block: the settings whose best designs it compares. ``({}, {})`` for a search that compares none."""
    from . import in_run as _in_run
    from . import optimise as _optimise  # late imports: both import this module
    from . import optimise_search as _search

    if not isinstance(protocol, dict):
        return {}, {}
    block = _optimise.block_of(protocol)
    grid = _search.study_grid(protocol if block is None else block)
    inside = _in_run.of_study(protocol) or {}
    return grid, {str(a): list(v) for a, v in grid.items() if isinstance(v, (list, tuple)) and len(v) > 1 and a not in inside}


def says_every(given: Any) -> bool:
    return isinstance(given, str) and given.strip().lower() == EVERY


def _lists_values(given: Any, values: list[Any]) -> bool:
    """Whether ``given`` is a list of values of a setting that runs ``values``, and not one value that is itself a list."""
    if not isinstance(given, (list, tuple)) or not given:
        return False
    if all(any(_is_value(g, v) for v in values) for g in given):
        return True
    forms = {_form(x) for x in values}
    return len(forms) == 1 and forms == {_form(g) for g in given}


def _form(value: Any) -> str:
    return "list" if isinstance(value, (list, tuple)) else "mapping" if isinstance(value, dict) else "one value"


def several_values(oracle: dict[str, Any], protocol: Any) -> dict[str, list[Any]]:
    """The settings a check's case gives several values: ``{setting: its values}``. Only a setting the study varies between
    its runs, given :data:`EVERY` or a list of values; a list that is itself one of the study's values, or of the same form
    as one of them, is that one value. The study's own values come first, in its order, then those it does not run (a
    limit, or a value the study ran before FI made it smaller): the check names them, so it is measured there too. ``{}``
    for every other case, which is one setting as written."""
    own = case_of(oracle)
    varied = study_settings(protocol)[1] if own is not None else {}
    out: dict[str, list[Any]] = {}
    for name, given in (own[0].items() if own is not None else ()):
        values = varied.get(str(name))
        if values is None or any(_is_value(given, v) for v in values):
            continue
        if says_every(given):
            out[name] = values
        elif _lists_values(given, values):
            out[name] = [v for v in values if any(_is_value(g, v) for g in given)]
            for g in given:
                if not any(_is_value(g, v) for v in out[name]):
                    out[name].append(g)
    return out


def values_not_run(oracle: dict[str, Any], protocol: Any) -> dict[str, list[Any]]:
    """The values a check's case lists for a setting the study varies that the study does not run: ``{setting: values}``."""
    varied = study_settings(protocol)[1]
    found = {a: [g for g in given if not any(_is_value(g, v) for v in varied[a])]
             for a, given in several_values(oracle, protocol).items()}
    return {a: v for a, v in found.items() if v}


def example_inputs(oracle: dict[str, Any], protocol: Any) -> dict[str, Any]:
    """The inputs a check of one of the plan's equations is made at: a check whose ``case`` names the equation by its id
    (``{"check_of": "E3"}``, under a name that is no setting of the study) and gives none of its inputs another value is made at the
    equation's own worked example, whose inputs the plan states by name (``protocol.model.equations[].example.inputs``). Without
    them the simulation took the study's own values, and a right one missed the expected value. Only for a check that the
    example's own output, as FI computes it, meets: a check at other inputs is left as the plan wrote it. ``{}`` for any other."""
    from . import equation_tests as _eqt  # late imports: both import this module
    from . import oracle_forms as _forms

    own = case_of(oracle)
    equations = {str(e["id"]).strip(): e for e in _eqt.eligible(protocol)} if own is not None else {}
    named = {k: v.strip() for k, v in own[0].items() if isinstance(v, str) and v.strip() in equations} if equations else {}
    if not named:
        return {}
    from . import in_run as _in_run

    settings = {*study_settings(protocol)[0], *(_in_run.of_study(protocol) or {})}
    asked = {eid for k, eid in named.items() if k not in settings}
    form = _forms.across_form(own[1])  # (a mean() over the trials of a random equation: its example states the mean)
    measure = form.text if form else own[1]
    for row in _eqt.example_rows(protocol) if asked else []:
        if row["id"] not in asked or row["state"] != "ok":
            continue
        output = row["expected"]
        # The output is the measure's number, or the one returned name the measure is a formula of.
        reads = _forms.names(measure)
        returned = [output] if isinstance(output, dict) else [{measure: output}, *([{reads[0]: output}] if len(reads) == 1 else [])]
        if any(_forms.passes_on({**oracle, "measure": measure}, r, oracle.get("case")) for r in returned):
            inputs = {str(k).strip(): v for k, v in equations[row["id"]]["example"]["inputs"].items()
                      if _forms._kept(str(k).strip()) in row["inputs"]}
            # a case that gives one of them another value is not made at the example
            return {} if any(k in inputs and not _is_value(v, inputs[k]) for k, v in own[0].items()) else inputs
    return {}


def settings_of(oracle: dict[str, Any], protocol: Any) -> list[dict[str, Any]]:
    """The settings a check is measured at, each a whole case. Every reader that runs a check or works out a number from its
    case takes them from here. One for almost every check: its ``case`` as the plan wrote it. For a case that gives settings
    several values (:func:`several_values`): each combination of them the study itself runs, together with the other settings
    of the case where those are values of the study too; the rest of the case as written. A listed value the study does not
    run is taken as a case that gives that one value is: as written, at each of the study's settings the rest of the case
    matches. ``[]`` for a check with no case, or when the study runs no such setting (:func:`settings_problem` says so). A
    check of an equation at its worked example has the example's inputs in its case (:func:`example_inputs`)."""
    import itertools

    from . import optimise_search as _search

    own = case_of(oracle)
    if own is None:
        return []
    own = ({**example_inputs(oracle, protocol), **own[0]}, own[1])
    several = several_values(oracle, protocol)
    if not several:
        return [own[0]]
    grid, varied = study_settings(protocol)
    for name, given in values_not_run(oracle, protocol).items():
        inside = [v for v in several[name] if not any(_is_value(v, g) for g in given)]
        return [case for one in ([inside] if inside else []) + given
                for case in settings_of({**oracle, "case": {**own[0], name: one}}, protocol)]
    wanted = {**{a: [g] for a, g in own[0].items() if any(_is_value(g, v) for v in varied.get(a, []))}, **several}
    axes = [a for a in grid if a in wanted]
    keep = {a: [i for i, v in enumerate(grid[a]) if any(_is_value(w, v) for w in wanted[a])] for a in axes}
    parts: list[dict[str, list[int]]] = [keep]
    if getattr(grid, "sub_studies", None):  # each part of the study runs only its own combinations
        whole = _search.StudyGrid({a: v if isinstance(v, (list, tuple)) else [v] for a, v in grid.items()}, (), grid.everywhere)
        chosen = [dict(zip(grid, _search._axis_choices(whole, sub))) for sub in grid.sub_studies]
        parts = [{a: [i for i in keep[a] if i in part[a]] for a in axes} for part in chosen]
    found: dict[tuple[int, ...], dict[str, Any]] = {}
    for part in parts:
        for picked in itertools.product(*(part[a] for a in axes)):
            found.setdefault(picked, {**own[0], **{a: grid[a][i] for a, i in zip(axes, picked) if a in several}})
    return list(found.values())


def readings_of(oracle: dict[str, Any], protocol: Any) -> list[dict[str, Any]]:
    """The cases a check's number is of: each of its settings (:func:`settings_of`), at each of the values its case lists for
    what one run compares inside it (:func:`core.trial_runner.readings`). For a reader that compares the check with a number of
    one case; a run of the check takes :func:`settings_of`, and is given the whole list."""
    from . import in_run as _in_run
    from . import trial_runner as _trials  # late imports: both import this module

    own, inside = case_of(oracle), _in_run.of_study(protocol)
    return [{**case, **at} for case in settings_of(oracle, protocol)
            for at in (_trials.readings(inside, case, own[1]) if inside and own is not None else [{}])]


def settings_problem(oracle: dict[str, Any], protocol: Any) -> str | None:
    """Why FI cannot tell at which settings to measure a check, or ``None``: its case says :data:`EVERY` for something the
    study does not vary between its runs, or no run of the study has the values it names together. Decided from the plan
    alone, so it is the plan's to fix and never counted against the code."""
    own = case_of(oracle)
    grid, varied = study_settings(protocol)
    if own is None or not isinstance(protocol, dict):
        return None
    for name, given in own[0].items():
        if says_every(given) and name not in varied and not any(_is_value(given, v) for v in _listed(grid.get(name))):
            return (f"its case says {name}: {EVERY!r}, and `{name}` is not a setting the study varies between its runs"
                    + (f" (it varies {', '.join(varied)})" if varied else ""))
    if not settings_of(oracle, protocol):
        return "no run of the study has the values of its case together (" + case_words(own[0]) + ")"
    return None


def _listed(values: Any) -> list[Any]:
    return list(values) if isinstance(values, (list, tuple)) else []


def case_words(case: Any) -> str:
    """A case, or part of one, in a line: ``dt=0.1, load=5``."""
    return ", ".join(f"{k}={v}" for k, v in case.items()) if isinstance(case, dict) else ""


def measured_case(oracle: dict[str, Any], judged_check: Any, protocol: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The one setting the number FI judged a check by comes from, as ``(the case of its run, at)``: the check's case, with
    the values of the farthest setting when it was measured at several (``settings`` of its record). ``at``: of the values
    its case lists for what one run compares inside it, the one the number is of; the run keeps the whole list."""
    from . import in_run as _in_run

    own, inside = case_of(oracle), _in_run.of_study(protocol) or {}
    at = (judged_check.get("settings") or {}).get("at") if isinstance(judged_check, dict) else None
    case = {**example_inputs(oracle, protocol), **(own[0] if own is not None else {})}
    in_run = {k: v for k, v in (at if isinstance(at, dict) else {}).items() if k in inside}
    return {**case, **{k: v for k, v in (at or {}).items() if k not in in_run}}, in_run


def settings_words(check: Any) -> str:
    """``the farthest of 11 settings, at dt=0.1`` for a check measured at several settings (``settings`` of its record), and
    how many of them gave no number; ``""`` for any other check."""
    s = check.get("settings") if isinstance(check, dict) else None
    if not isinstance(s, dict) or not s.get("count"):
        return ""
    count, measured = int(s["count"]), int(s.get("measured") or 0)
    where = {k: v for k, v in (s.get("at") or {}).items() if k not in (s.get("unread") or [])}
    at = f", at {case_words(where)}" if where else ""
    if s.get("unread"):
        return (f"measured at {measured} of its {count} settings, as the code never used "
                + ", ".join(repr(str(n)) for n in s["unread"]) + at)
    if not measured:
        return f"no number at any of its {count} settings"
    return (f"the farthest of {count} settings" if measured == count else
            f"the farthest of the {measured} of its {count} settings that gave a number") + at


def own_value_words(check: Any) -> str:
    """For a check measured on its case as written: the settings the study varies that its case leaves out and the code took
    its own value for, while it left an entry of the case unused (FI's record of its runs, ``unread`` and ``defaults``), so
    a person sees the number is of one setting only; ``""`` for any other check."""
    if not isinstance(check, dict) or check.get("settings") or not check.get("unread") or not check.get("defaults"):
        return ""
    return ("measured at one setting only: the code used no "
            + " or ".join(repr(str(n)) for n in check["unread"]) + " of the check's case and took its own value for "
            + ", ".join(repr(str(n)) for n in check["defaults"]) + ", which the study varies")


def how_measured(check: Any) -> str:
    """How a judged check's number was had, in a few words: at which of its settings, over which trials."""
    from . import mc_error as _mc

    return "; ".join(w for w in (settings_words(check), _mc.words(mc_of(check))) if w)


_STEP_KEYS = ("dt", "h", "step", "dx", "delta_t", "timestep", "step_size")


def loose_tolerance(oracle: dict[str, Any]) -> str | None:
    """A sentence when the oracle claims an order of accuracy (``order``, 2 or more) on a case with a step size below 1 and its
    tolerance could not tell that method from a first-order one: an error of about ``step ** order`` is what the claimed
    method gives and about ``step`` what a first-order one gives, and a tolerance above the geometric middle of the two,
    ``step ** ((1 + order) / 2)``, lets both through. ``None`` otherwise. A warning, never a verdict: the constant in front of
    the error is not known."""
    order, expected, limit, _ = (_num(oracle.get("order")),) + limit_of(oracle)
    case = oracle.get("case")
    if order is None or order < 2 or limit is None or expected is None or not isinstance(case, dict):
        return None
    step = next((_num(case[k]) for k in _STEP_KEYS if k in case and _num(case[k]) is not None), None)
    if step is None or not 0 < step < 1:
        return None
    scale = abs(expected) if expected != 0 else 1.0
    middle = step ** ((1 + order) / 2)
    if limit / scale < middle:
        return None
    return (
        f"the oracle {str(oracle['name']).strip()!r} claims order {_fmt(order)} at step {_fmt(step)}, but its tolerance "
        f"({_fmt(limit / scale)}) is above {_fmt(middle)}: a first-order method would pass it too"
    )

# --- what kind of check, and where its expected value comes from ---------------------------------------------------
#
# A check is only as good as its expected value, and the plan (a model) writes that value. A real quest expected an RK4
# error of 1.637e-08 where the true one is 3.33241e-07, and nothing said where the number came from, so nobody could
# tell whether the simulation or the check was wrong. Each oracle therefore names its kind (one of six) and a
# ``reference`` the engine reads: a derivation with its steps written, a source this quest retrieved (by the [n] the
# plan's literature uses, its title or its DOI), an equation of the plan's model (E1, E2...) whose own source counts, or,
# for a second implementation, what code it does not share. A reference to anything else (a source recalled from
# memory) is not a source a reader can check.

#: The six kinds of check against a known answer, and how the plan says each in words.
KINDS: dict[str, str] = {
    "special_case": "a special or limiting case with a known answer",
    "invariant": "a conserved quantity or other invariant",
    "symmetry": "a symmetry or scaling law",
    "second_implementation": "an independent second implementation",
    "convergence_rate": "a convergence rate",
    "published_value": "a published benchmark value",
}
# The names used before these six (the plan asked for them), and other words a model writes for one of the six.
_KIND_WORDS = {
    "closed_form": "special_case", "limiting_case": "special_case", "exact_small_case": "special_case",
    "exact_solution": "special_case", "analytic": "special_case", "analytical": "special_case", "limit": "special_case",
    "known_case": "special_case", "small_case": "special_case",
    "conservation": "invariant", "conservation_law": "invariant", "conserved_quantity": "invariant",
    "scaling": "symmetry", "symmetry_scaling": "symmetry", "scaling_law": "symmetry",
    "independent_implementation": "second_implementation", "second_method": "second_implementation",
    "convergence": "convergence_rate", "convergence_order": "convergence_rate", "order_of_accuracy": "convergence_rate",
    "benchmark": "published_value", "published_benchmark": "published_value", "benchmark_value": "published_value",
    "literature_value": "published_value",
    # Words a real plan wrote for a check whose kind is one of the six (a normalised source integrates to 1 whatever
    # the parameters: an invariant; a source symmetric about x = 0 has a zero x-centroid: a symmetry).
    "normalization": "invariant", "normalisation": "invariant", "normalized": "invariant", "normalised": "invariant",
    "sum_rule": "invariant", "unit_integral": "invariant", "mass_balance": "invariant", "energy_balance": "invariant",
    "balance": "invariant", "conserved": "invariant", "invariance": "invariant",
    "symmetric": "symmetry", "antisymmetry": "symmetry", "antisymmetric": "symmetry", "mirror": "symmetry",
    "reflection": "symmetry", "reciprocity": "symmetry", "isotropy": "symmetry", "self_similarity": "symmetry",
    "exact": "special_case", "closed": "special_case", "analytic_solution": "special_case",
    "analytical_solution": "special_case", "limiting": "special_case", "asymptotic": "special_case",
    "cross_check": "second_implementation", "independent": "second_implementation",
    "order": "convergence_rate", "grid_convergence": "convergence_rate", "mesh_convergence": "convergence_rate",
    "published": "published_value", "literature": "published_value", "reference_value": "published_value",
    "experimental_value": "published_value", "measured_value": "published_value",
}
# Words that name a kind only as a whole ("independent_implementation"), never as one word of a longer name: a
# grid-independence check is not a second implementation, and a "zeroth order limit" is not a convergence rate.
_WHOLE_ONLY = frozenset({"independent", "order"})
# The keys a model writes an oracle's kind under, and its reference under, besides `kind` and `reference`: read as
# them, never renamed in the plan (a protocol frozen with them must hash as it was written).
_KIND_KEYS = ("kind", "type", "oracle_type", "check_type", "category")
_REFERENCE_KEYS = ("reference", "ref", "references", "citation", "justification", "provenance", "expected_source",
                   "expected_from")
# Keys that often mean something else on a check (the illumination `source`, a `basis` of functions): read as the
# reference only when what they hold looks like one ([n], a DOI, a derivation, an equation of the model).
_MAYBE_REFERENCE_KEYS = ("source", "sources", "basis")
# What such a value must START with: a citation ([2], [1, 3]), a DOI, a derivation, or an equation id (E1, case as written).
_LOOKS_LIKE_REFERENCE_RE = re.compile(
    r"^\s*(?:\[\s*W?\d+\s*(?:[,–-]\s*W?\d+\s*)*\]|(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?10\.\d{4,9}/"
    r"|(?i:derivation|derived)\b|E\d+\b)")
# A reference written inside the check's own text: "... (derivation: the integral of q over the domain = 1)". Not
# "source:", which in optics or acoustics is the thing being simulated.
_IN_CHECK_RE = re.compile(r"(?:^|[\s(;,.])(derivation|derived|reference)\s*:\s*", re.IGNORECASE)


def _text(value: Any) -> str:
    """``value`` as one line of text: a list joined with ``;``, a mapping as ``key: value`` pairs, a number as written."""
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (list, tuple)):
        return "; ".join(t for t in (_text(v) for v in value) if t)
    if isinstance(value, dict):
        return "; ".join(f"{k}: {t}" for k, t in ((k, _text(v)) for k, v in value.items()) if t)
    return " ".join(str(value).split())


def kind_of(oracle: dict[str, Any]) -> str | None:
    """The oracle's kind as one of :data:`KINDS` (an older or looser name read as the kind it means, a kind written in
    more words by the first word that names one, ``type`` or ``category`` read as ``kind``); ``None`` when it names none
    of them. The plan keeps what was written: only what the engine reads is mapped."""
    written = next((t for t in (_text(oracle.get(k)) for k in _KIND_KEYS) if t), "")
    word = re.sub(r"[\s\-/]+", "_", written.strip().lower()).strip("_")
    if not word:
        return None
    if word in KINDS or word in _KIND_WORDS:
        return word if word in KINDS else _KIND_WORDS[word]
    # "horizontal_symmetry", "mass conservation check", "closed-form limit": the first word that names a kind.
    for token in (t for t in re.split(r"[^a-z]+", word) if t and t not in _WHOLE_ONLY):
        if token in KINDS or token in _KIND_WORDS:
            return token if token in KINDS else _KIND_WORDS[token]
    return None


def kind_written(oracle: dict[str, Any]) -> str:
    """The kind as the plan wrote it (under ``kind``, ``type``, ...), or ``""``."""
    return next((t for t in (_text(oracle.get(k)) for k in _KIND_KEYS) if t), "")


def reference_of(oracle: dict[str, Any]) -> str:
    """Where the oracle says its expected value comes from, as one line: its ``reference``, or the same thing written
    under another key (``source``, ``basis``, ``derivation`` ...), or written inside its ``check`` ("... (derivation:
    ...)"). ``""`` when it says nowhere. Read, never written back: the plan keeps what was written."""
    for key in _REFERENCE_KEYS:
        text = _text(oracle.get(key))
        if text:
            return text
    for key in _MAYBE_REFERENCE_KEYS:
        text = _text(oracle.get(key))
        if text and _LOOKS_LIKE_REFERENCE_RE.search(text):
            return text
    derivation = _text(oracle.get("derivation"))
    if derivation:
        return derivation if _DERIVATION_RE.match(derivation) else f"derivation: {derivation}"
    check = _text(oracle.get("check"))
    found = _IN_CHECK_RE.search(check)
    if found:
        rest = check[found.end():]
        # Up to the parenthesis it is written in, when it is written in one.
        if found.group(0).lstrip().startswith("("):
            depth, end = 1, len(rest)
            for i, ch in enumerate(rest):
                depth += 1 if ch == "(" else -1 if ch == ")" else 0
                if depth == 0:
                    end = i
                    break
            rest = rest[:end]
        rest = rest.strip()
        if rest:
            return f"derivation: {rest}" if found.group(1).lower().startswith("deriv") else rest
    return ""


def _doi(text: Any) -> str:
    """A DOI in one form: lower case, without a ``https://doi.org/`` or ``doi:`` prefix or trailing punctuation."""
    doi = str(text or "").strip().lower()
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", doi)
    return doi.rstrip(".,;:”’\"'")


def retrieved_sources(labelled: list[tuple[str, dict[str, Any]]]) -> list[dict[str, str]]:
    """The quest's retrieved sources as the checks below match them: ``(label, metadata)`` pairs, the labels the plan's
    literature list and the paper use ([1], [W1]), become ``{label, title, doi, url}``."""
    out = []
    for label, meta in labelled:
        out.append({
            "label": str(label), "title": " ".join(str(meta.get("title") or "").split()),
            "doi": _doi(meta.get("doi")), "url": str(meta.get("url") or "").strip().lower(),
        })
    return out


def sources_block(sources: list[dict[str, str]]) -> list[str]:
    """The numbered list of the sources this quest retrieved, one line each, as a check cites them ([n])."""
    rows = []
    for s in sources if isinstance(sources, list) else []:
        if isinstance(s, dict) and s.get("label"):
            doi = f" (DOI {s['doi']})" if s.get("doi") else ""
            rows.append(f"- [{s['label']}] {' '.join(str(s.get('title') or '(untitled)').replace('`', chr(39)).split())}{doi}")
    return rows


# A citation label, alone or in a group or range: [2], [1, 3], [1-3], [W1]. Not an index such as y[10].
_LABEL_RE = re.compile(r"(?<![\w\)])\[\s*(W?\d+(?:\s*[,–\-]\s*W?\d+)*)\s*\]", re.IGNORECASE)
# A DOI up to whitespace; parentheses inside it are kept (10.1016/0021-9991(76)90041-3), and a closing bracket or
# punctuation that ends the sentence is not.
_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?\b10\.\d{4,9}/\S+", re.IGNORECASE)
_DERIVATION_RE = re.compile(r"^\s*(?:derivation|derived)\b[\s:.\-–—]*", re.IGNORECASE)
# A source named by author and year (Butcher 2008, Hairer et al. (1993)): a source, not a derivation.
_AUTHOR_YEAR_RE = re.compile(
    r"\b(?!(?:January|February|March|April|May|June|July|August|September|October|November|December)\b)"
    r"[A-Z][a-zÀ-ſ'\-]{2,}(?: et al\.?| (?:and|&) [A-Z][a-zÀ-ſ'\-]{2,})?,? \(?(?:1[6-9]\d\d|20\d\d)\b\)?")
# Words that say a value was taken from somewhere rather than worked out.
_RECALLED_RE = re.compile(
    r"\b(?:text ?book|handbook|recalled|from memory|well[- ]known value|known value|the literature)\b"
    r"|\b[A-Z][a-z]+[’']s (?:book|text|table|paper|monograph)\b",
    re.IGNORECASE,
)
# Steps that only point elsewhere ("from Butcher 2008", "see the handbook") are not steps.
_POINTER_RE = re.compile(r"^(?:from|see|in|as in|according to|following|per|cf\.?)\b", re.IGNORECASE)
# A step of a derivation states a relation (y(1) = exp(-1) = 0.3679); a number alone can be the recalled value.
_MATH_RE = re.compile(r"[=<>≈≤≥→]")
# What a second implementation says about the code it does not share with the simulation: a negation about code.
_NOT_SHARED_RE = re.compile(
    r"shar(?:es?|ing) no(?:\s+[\w-]+){0,2}\s+(?:code|function|module|routine|part)\b|(?:does not|doesn[’']t|do not|don[’']t) share\b"
    r"|no (?:shared|common) code|no code (?:in common|with|shared)"
    r"|(?:does not|doesn[’']t|without) (?:use|call|reuse|import|using|calling|reusing|importing)\b[^.;]{0,60}"
    r"\b(?:code|simulation|function|module|stepper|solver|routine|simulate\.py|run_trial|run_cell)\b"
    r"|independent(?:ly)? of the simulation(?:'s)?(?: code)?|written from scratch",
    re.IGNORECASE,
)
# A derivation shorter than this names one; it does not write its steps ("error = 1.637e-08" is a value recalled, not
# worked out). A fact true by definition or by construction may be shorter ("S = 1 by definition").
_MIN_STEPS = 20
_MIN_DEFINITION = 12
_BY_DEFINITION_RE = re.compile(r"\bby (?:definition|construction)\b", re.IGNORECASE)
#: What a derivation must hold, in the words a person reads when one does not: at least one equation showing how the
#: expected value follows. The example is not tied to any one field.
DERIVATION_RULE = ("write at least one equation (with `=`, or a relation such as `≈` or `<`) that shows how the "
                   "expected value follows (for example `integral of S over the domain = 1, because S is normalised`, "
                   "or `x-centroid = 0 by the symmetry S(-x) = S(x)`)")
# A title shorter than this (in words) is too generic to count as naming a source ("Monte Carlo Methods").
_MIN_TITLE_WORDS = 5


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _labels_in(group: str) -> list[str]:
    """The labels of one bracket: ``1, 3`` gives 1 and 3; ``1-3`` gives 1, 2 and 3."""
    out: list[str] = []
    for part in re.split(r"\s*,\s*", group.upper()):
        bounds = re.split(r"\s*[–\-]\s*", part)
        if len(bounds) == 2 and bounds[0].lstrip("W").isdigit() and bounds[1].lstrip("W").isdigit():
            web = bounds[0].startswith("W")
            low, high = int(bounds[0].lstrip("W")), int(bounds[1].lstrip("W"))
            if 0 < high - low <= 50:
                out.extend(f"{'W' if web else ''}{n}" for n in range(low, high + 1))
                continue
        out.extend(b for b in bounds if b)
    return out


def _is_index(text: str, start: int) -> bool:
    """Whether the bracket at ``start`` indexes a symbol (``u [1]``, ``x1 [2]``, ``y_0 [1]``) rather than cites a source: it
    follows a lone letter, or a name with a digit or an underscore in it, which is how a variable is written and not how
    a source is named."""
    before = re.search(r"([A-Za-z][A-Za-z0-9_]*)\s*$", text[:start])
    if before is None or (before.start() > 0 and (text[before.start() - 1].isalnum() or text[before.start() - 1] == "_")):
        return False
    word = before.group(1)
    return len(word) == 1 or any(c.isdigit() or c == "_" for c in word)


def _code_list(text: str, start: int, group: str) -> bool:
    """Whether the bracket at ``start`` holding several numbers (``group``) is a list or an interval, not a citation:
    one with a 0 in it (``[0, 1]``: no source is numbered 0), one assigned to a name (``y0=[1, 2]``,
    ``t_span = [1, 10]``), or one passed to a call (``solve_ivp(f, [1, 10], y)``). One number alone is always read as a
    citation, so a ``[0]`` is a citation of a source that does not exist."""
    before = text[:start].rstrip()
    numbers = re.split(r"\s*[,–\-]\s*", group.strip())
    if len(numbers) < 2:
        return False  # one number alone ([2], even `ref=[2]`) is read as a citation
    if any(n.upper().lstrip("W").strip("0") == "" for n in numbers):
        return True
    # Assigned to a name (`y0=[1, 2]`, `t_span = [1, 10]`), not compared (`==`, `<=`).
    if re.search(r"(?<![=<>!])[A-Za-z_]\w*\s*:?=$", before):
        return True
    # An argument of a call still open (`solve_ivp(f, [1, 10], y)`): just after `name(` or after a comma inside it.
    depth = 0
    for i in range(len(before) - 1, -1, -1):
        ch = before[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                return bool(re.search(r"[A-Za-z_]\w*$", before[:i])) and before.endswith(("(", ","))
            depth -= 1
    return False


def labels_note(sources: list[dict[str, str]]) -> str:
    """The labels of the sources this quest found, as a reader can use them (``[1]–[14] and [W1]–[W3]``; a gap is
    shown, ``[1]–[2], [5]``), or ``""``."""
    def span(numbers: list[int], prefix: str) -> str:
        runs: list[list[int]] = []
        for n in sorted(set(numbers)):
            if runs and n == runs[-1][1] + 1:
                runs[-1][1] = n
            else:
                runs.append([n, n])
        return ", ".join(f"[{prefix}{lo}]" if lo == hi else f"[{prefix}{lo}]–[{prefix}{hi}]" for lo, hi in runs)

    labels = [str(s.get("label") or "").upper() for s in sources if isinstance(s, dict)] if isinstance(sources, list) else []
    plain = [int(x) for x in labels if x.isdigit()]
    web = [int(x[1:]) for x in labels if x.startswith("W") and x[1:].isdigit()]
    return " and ".join(p for p in (span(plain, ""), span(web, "W")) if p)


def _not_found(missing: list[str], sources: list[dict[str, str]]) -> str:
    """``missing`` and why they cannot be used, plainly: ``[0] is not one of the sources this quest found (they are
    [1]–[14])``. A DOI that is missing is said as before."""
    labels = [m for m in missing if m.startswith("[")]
    names = ", ".join(missing)
    if not labels:
        return f"{names}, which this quest did not retrieve"
    found = labels_note(sources)
    one = len(labels) == 1
    return (f"{names}, which this quest did not retrieve: {', '.join(labels)} {'is' if one else 'are'} not "
            f"{'one' if one else 'any'} of the sources this quest found ("
            + (f"they are {found}" if found else "it found none it can number") + ")")


def _cites(text: str, sources: list[dict[str, str]]) -> tuple[list[str], list[str]]:
    """``(what text cites that the quest retrieved, what it cites that it did not)``: a [n] label (alone, grouped or a
    range), a DOI, or the title of a retrieved source (five words or more) written into it."""
    sources = [s for s in sources if isinstance(s, dict)] if isinstance(sources, list) else []
    labels = {str(s.get("label") or "").upper() for s in sources}
    found, missing = [], []
    for match in _LABEL_RE.finditer(text):
        group = match.group(1)
        if _code_list(text, match.start(), group) or _is_index(text, match.start()):
            continue
        for label in _labels_in(group):
            (found if label in labels else missing).append(f"[{label}]")
    dois = {_doi(s.get("doi")) for s in sources if s.get("doi")}
    for raw in _DOI_RE.findall(text):
        doi = _doi(raw)
        while doi.endswith(")") and doi.count(")") > doi.count("("):
            doi = _doi(doi[:-1])
        doi = doi.rstrip("]")
        (found if doi in dois else missing).append(doi)
    flat = f" {_words(text)} "
    for s in sources:
        title = _words(str(s.get("title") or ""))
        if len(title.split()) >= _MIN_TITLE_WORDS and f" {title} " in flat:
            found.append(f"[{s.get('label')}]")
    return list(dict.fromkeys(found)), list(dict.fromkeys(missing))


# The keys a model writes each part of the model behind the numbers under, besides the ones the plan asks for. Read as
# them, never renamed in the plan (a protocol frozen with them must hash as it was written).
_SUMMARY_KEYS = ("summary", "description", "what_produces_the_numbers", "overview", "statement", "model")
# Read as the summary only when they hold a phrase (three words or more), not a bare label such as "Hopkins".
_LABEL_KEYS = ("name", "title", "type")
# Equations written as one text: a new line starts one, and so does a `;` followed by an id (`; E2: ...`); a `;` inside a
# formula (f(x; t)) does not.
_EQ_SPLIT_RE = re.compile(r"\n+|;\s*(?=\(?E\d+\s*[:)=])")
_ASSUMPTION_KEYS = ("assumptions", "assumption", "assumes", "hypotheses")
_HOLDS_KEYS = ("holds_for", "valid_for", "validity", "valid_range", "range_of_validity", "regime", "applicability",
               "domain", "holds", "limits")
_EQUATION_KEYS = ("equations", "governing_equations", "key_equations", "core_equations", "equation", "formulas",
                  "formulae")
_FORMULA_KEYS = ("formula", "equation", "expression", "eq", "latex")
_EQ_SOURCE_KEYS = ("source", "reference", "ref", "citation", "sources")
# "E1: q(x) = ...", "E2 = ...", "(E3) ..." at the start of an equation written as text.
_EQ_ID_RE = re.compile(r"^\s*\(?\s*(E\d+)\s*\)?\s*[:.)\-–—]\s*", re.IGNORECASE)


def equation_items(value: Any) -> list[dict[str, Any]]:
    """The equations of a model as the engine reads them, each a mapping with an ``id`` (E1, E2 ... given in order to
    one written without), a ``formula``, a ``role`` and a ``source``, from the shapes a model writes: a list of mappings,
    a list of lines of text ("E1: y = x"), a mapping of id to formula, or one text with a line per equation."""
    if isinstance(value, str):
        value = [part for part in _EQ_SPLIT_RE.split(value) if part.strip()]
    if isinstance(value, dict):
        if value and all(re.match(r"^\s*E?\d+\s*$", str(k), re.IGNORECASE) for k in value):
            value = [{**v, "id": k} if isinstance(v, dict) else {"id": k, "formula": v} for k, v in value.items()]
        else:
            value = [value]
    if not isinstance(value, list):
        return []
    from .plan import _ROLE_WORDS  # noqa: PLC0415 -- plan imports this module lazily, so no cycle at import time

    out: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str) or (not isinstance(item, dict) and isinstance(item, (int, float))):
            text = _text(item)
            found = _EQ_ID_RE.match(text)
            item = {"id": found.group(1).upper(), "formula": text[found.end():]} if found else {"formula": text}
        if not isinstance(item, dict):
            continue
        eq = dict(item)
        if not _text(eq.get("formula")):
            eq["formula"] = next((t for t in (_text(item.get(k)) for k in _FORMULA_KEYS) if t), "")
        if not _text(eq.get("source")):
            eq["source"] = next((t for t in (_text(item.get(k)) for k in _EQ_SOURCE_KEYS) if t), "")
        role = _text(eq.get("role")).lower()
        if role:
            eq["role"] = _ROLE_WORDS.get(role, role)
        if not _text(eq.get("formula")) and not _text(eq.get("id")):
            continue
        out.append(eq)
    taken = {_text(e.get("id")).upper() for e in out if _text(e.get("id"))}
    n = 1
    for eq in out:
        if not _text(eq.get("id")):
            while f"E{n}" in taken:
                n += 1
            eq["id"] = f"E{n}"
            taken.add(eq["id"])
        eq["id"] = _text(eq["id"])
        if eq["id"].isdigit():
            eq["id"] = f"E{eq['id']}"
        elif re.fullmatch(r"e\d+", eq["id"]):
            eq["id"] = eq["id"].upper()
    return out


def model_view(model: Any) -> dict[str, Any] | None:
    """The model behind the numbers as the engine reads it: ``summary``, ``assumptions`` (a list), ``holds_for`` and
    ``equations`` (:func:`equation_items`), each taken from the key the plan asks for or the one a model wrote instead
    (``description``, ``governing_equations`` ...). ``None`` when the plan has no model. The plan keeps what was written."""
    if isinstance(model, str) and model.strip():
        return {"summary": " ".join(model.split()), "assumptions": [], "holds_for": "", "equations": []}
    if not isinstance(model, dict):
        return None

    def first(keys: tuple[str, ...]) -> Any:
        return next((model[k] for k in keys if _text(model.get(k))), None)

    assumptions = first(_ASSUMPTION_KEYS)
    if isinstance(assumptions, str):
        assumptions = [a for a in re.split(r"[\n;]+", assumptions) if a.strip()]
    elif isinstance(assumptions, dict):
        assumptions = [f"{k}: {_text(v)}" for k, v in assumptions.items() if _text(v)]
    summary = _text(first(_SUMMARY_KEYS)) or next(
        (t for t in (_text(model.get(k)) for k in _LABEL_KEYS) if len(t.split()) >= 3), "")
    return {
        "summary": summary,
        "assumptions": [t for t in (_text(a) for a in assumptions or []) if t] if isinstance(assumptions, list) else [],
        "holds_for": _text(first(_HOLDS_KEYS)),
        "equations": equation_items(first(_EQUATION_KEYS)),
    }


def model_missing(protocol: dict[str, Any] | None) -> list[str]:
    """What the model behind the numbers leaves out, in words a person reads: what produces the numbers, what it
    assumes, its equations (all three when the plan has no model). Empty when all are there."""
    view = model_view(protocol.get("model") if isinstance(protocol, dict) else None)
    if view is None:
        return ["what produces the numbers", "what it assumes", "its equations"]
    return [label for label, present in (("what produces the numbers", view["summary"]),
                                         ("what it assumes", view["assumptions"]),
                                         ("its equations", view["equations"])) if not present]


def _equations(protocol: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    view = model_view(protocol.get("model") if isinstance(protocol, dict) else None)
    items = view["equations"] if view else []
    return {str(e.get("id")).strip().upper(): e for e in items if isinstance(e, dict) and str(e.get("id") or "").strip()}


def _label_texts(source: str) -> list[str]:
    """The comments and the function and class docstrings of a Python source: where a label such as ``# E1`` is written.
    Code and other string literals are not labels (``E1`` as a variable name, or inside a formula string, says nothing
    about where E1 is), and neither is the module's docstring, which marks no code."""
    import ast
    import io
    import tokenize

    texts: list[str] = []
    try:
        texts += [tok.string for tok in tokenize.generate_tokens(io.StringIO(source).readline)
                  if tok.type == tokenize.COMMENT]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        texts += [line.split("#", 1)[1] for line in source.splitlines() if "#" in line]
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return texts
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                texts.append(doc)
    return texts


def generating_equations(protocol: dict[str, Any] | None) -> list[str]:
    """The ids of the plan's equations whose role is ``generates`` (the simulation computes the data with them), as the
    plan writes them."""
    view = model_view(protocol.get("model") if isinstance(protocol, dict) else None)
    out: list[str] = []
    for eq in view["equations"] if view else []:
        if isinstance(eq, dict) and str(eq.get("role") or "").strip().lower() == "generates":
            eid = str(eq.get("id") or "").strip()
            if eid and eid not in out:
                out.append(eid)
    return out


_LABEL_RANGE_RE = re.compile(r"(?<![\w.])([A-Za-z]+)(\d+)\s*(?:-|–|—|\.\.|to)\s*\1?(\d+)(?!\w|\.\d)", re.IGNORECASE)


def _labelled_in(eid: str, texts: str) -> bool:
    """Whether ``eid`` is named in ``texts``, alone (``# E1``) or inside a range (``# E1-E3``, ``# E1 to 3``)."""
    if re.search(rf"(?<![\w.]){re.escape(eid)}(?!\w|\.\d)", texts, re.IGNORECASE):
        return True
    parts = re.fullmatch(r"([A-Za-z]+)(\d+)", eid)
    if not parts:
        return False
    prefix, number = parts.group(1).lower(), int(parts.group(2))
    return any(m.group(1).lower() == prefix and int(m.group(2)) <= number <= int(m.group(3))
               for m in _LABEL_RANGE_RE.finditer(texts))


def _defines(source: str, name: str) -> bool:
    """Whether ``source`` defines a function called ``name`` at its top level (read, never run)."""
    import ast

    try:
        tree = ast.parse(source or "")
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name for n in tree.body)


def unlabelled_equations(protocol: dict[str, Any] | None, source: str | dict[str, str],
                         names: dict[str, str] | None = None) -> list[str]:
    """The ``generates`` equations of the plan whose id no comment or function docstring of the simulation carries (a
    label such as ``# E1`` on or above the code that implements it, or a range ``# E1-E3``). ``source`` is the
    simulation's text, or ``{file name: text}`` for a simulation with helper modules. Only the labelled mapping is
    read, not the mathematics: a label says where to look, not that the code there is right. Ids match in any case.
    ``names``: the function the code outline names for each equation (``implements``); an equation whose function the
    outline names and the code defines is mapped by that, and needs no label (the outline is where the mapping was
    fixed, so asking the model for a comment as well said the same thing twice)."""
    wanted = generating_equations(protocol)
    if not wanted:
        return []
    sources = list(source.values() if isinstance(source, dict) else [source])
    texts = "\n".join(t for s in sources for t in _label_texts(s or ""))
    named = {str(k).strip().upper(): str(v).strip() for k, v in (names or {}).items() if str(v or "").strip()}
    return [eid for eid in wanted if not _labelled_in(eid, texts)
            and not (named.get(eid.upper()) and any(_defines(s or "", named[eid.upper()]) for s in sources))]


def label_gaps(protocol: dict[str, Any] | None, source: str | dict[str, str], script: str,
               names: dict[str, str] | None = None) -> list[str]:
    """One sentence for the equations of the plan the simulation (``script``, its file name) does not say it implements
    (empty when every ``generates`` equation is labelled, or the plan lists none; ``names``: see
    :func:`unlabelled_equations`)."""
    missing = unlabelled_equations(protocol, source, names)
    if not missing:
        return []
    listed = ", ".join(missing)
    return [f"{script} does not mark where it implements equation{'s' if len(missing) > 1 else ''} {listed} of the model "
            f"behind the numbers (a comment such as `# {missing[0]}` on or above the code that computes it), so a wrong "
            "number cannot be traced to the equation or to the code"]


def _derivation_steps(text: str) -> str | None:
    """The steps after a leading "derivation" (``None`` when the text does not start with one)."""
    match = _DERIVATION_RE.match(text)
    return text[match.end():].strip() if match else None


def _steps_problem(steps: str, sources: list[dict[str, str]]) -> str | None:
    """Why the steps of a derivation are not steps a reader can follow (too short, only a pointer elsewhere, nothing to
    compute with, or a source the quest did not retrieve), or ``None``."""
    shortest = _MIN_DEFINITION if _BY_DEFINITION_RE.search(steps) else _MIN_STEPS
    if len(steps) < shortest or not _MATH_RE.search(steps):
        return f"does not show how the value follows: {DERIVATION_RULE}"
    found, missing = _cites(steps, sources)
    if missing:
        return f"rests on {_not_found(missing, sources)}"
    named = [m.group(0).strip().rstrip(")") for m in _AUTHOR_YEAR_RE.finditer(steps)]
    if not found and (_RECALLED_RE.search(steps) or (_POINTER_RE.match(steps) and named)):
        return "takes its value from a source this quest did not retrieve, not from steps written out"
    if named and not found:
        return f"rests on {', '.join(dict.fromkeys(named))}, which is not a source this quest retrieved"
    return None


def equation_problem(eq: dict[str, Any], sources: list[dict[str, str]]) -> str | None:
    """Why an equation of the model has no source a reader can check, or ``None`` when it has one."""
    eid = str(eq.get("id") or "?").strip()
    source = _text(eq.get("source")) or next((t for t in (_text(eq.get(k)) for k in _EQ_SOURCE_KEYS) if t), "")
    if not source:
        return (f"equation {eid} names no source: give the [n] of a source this quest retrieved, or `derivation` with "
                "the steps written in `derivation`")
    steps = _derivation_steps(source)
    if steps is not None:
        why = _steps_problem(" ".join(f"{steps} {eq.get('derivation') or ''}".split()), sources)
        return f"equation {eid} is marked as a derivation, but it {why}" if why else None
    found, missing = _cites(source, sources)
    if missing:
        return f"equation {eid} cites {_not_found(missing, sources)}"
    if found:
        return None
    return (f"equation {eid} cites a source this quest did not retrieve (“{source[:80]}”): a source recalled "
            "from memory does not count; cite a retrieved source by its [n], or write the derivation")


_EQUATION_FIELDS = ("reference", "derivation", "measure", "equation", "equations", "check")


def equation_ids_in(oracle: dict[str, Any]) -> set[str]:
    """The ids of the model's equations (``E1``, ``E2`` ...) a check names in its reference, derivation, measure or equation
    fields, as upper-case ids. Empty when it names none: such a check does not rest on the model."""
    found: set[str] = set()
    for key in _EQUATION_FIELDS:
        value = oracle.get(key)
        values = value if isinstance(value, (list, tuple)) else [value]
        for v in values:
            if isinstance(v, str):
                found.update(f"E{n}" for n in re.findall(r"(?<![\w.])E(\d+)(?!\w|\.\d)", v))
    return found


def reference_problem(oracle: dict[str, Any], protocol: dict[str, Any] | None,
                      sources: list[dict[str, str]]) -> str | None:
    """Why the oracle's expected value has no source a reader can check, or ``None`` when it has one."""
    name = str(oracle.get("name") or "?").strip()
    ref = reference_of(oracle)
    if not ref:
        return f"the check {name!r} does not say where its expected value comes from (its `reference` is empty)"
    steps = _derivation_steps(ref)
    if steps is not None:
        why = _steps_problem(steps, sources)
        return f"the check {name!r} names a derivation for its expected value, but it {why}" if why else None
    found, missing = _cites(ref, sources)
    if missing:
        return f"the check {name!r} takes its expected value from {_not_found(missing, sources)}"
    equations = _equations(protocol)
    cited = [eid for eid in equations
             if re.search(rf"(?<![\w.]){re.escape(eid)}(?!\w|\.\d)", ref, re.IGNORECASE)]
    for eid in cited:
        why = equation_problem(equations[eid], sources)
        if why:
            return f"the check {name!r} rests on equation {eid}, and {why}"
    if cited or found:
        return None
    if kind_of(oracle) == "second_implementation" or re.search(r"(second|independent) (implementation|solver|method)", ref, re.I):
        if _NOT_SHARED_RE.search(ref):
            return None
        return (f"the check {name!r} compares with a second implementation but does not say what code it does not share "
                "with the simulation (write, for example, “shares no code with the simulation: it uses "
                "scipy's solve_ivp”)")
    unknown = [f"E{n}" for n in dict.fromkeys(re.findall(r"\bE(\d+)\b", ref))]
    if unknown:
        return (f"the check {name!r} rests on equation {', '.join(unknown)}, which the model behind the numbers does not "
                "list")
    return f"the check {name!r} takes its expected value from a source this quest did not retrieve (“{ref[:80]}”)"


def validates(oracle: dict[str, Any], protocol: dict[str, Any] | None, sources: list[dict[str, str]]) -> bool:
    """Whether a passing check is evidence the code is right independently of the plan's own working: a second
    implementation that shares no code with the simulation, or an expected value taken from a source this quest
    retrieved (cited in the check's reference, or in the source of a model equation the reference names). A value the
    plan's model derived itself (a `derivation`, an equation whose source is a derivation) shows only that the code
    agrees with the plan, not that either is right."""
    ref = reference_of(oracle)
    if kind_of(oracle) == "second_implementation" and _NOT_SHARED_RE.search(ref):
        return True  # one route; a second implementation that cites a retrieved source also validates by the other
    if _derivation_steps(ref) is None and _cites(ref, sources)[0]:
        return True
    for eid, eq in _equations(protocol).items():
        if re.search(rf"(?<![\w.]){re.escape(eid)}(?!\w|\.\d)", ref, re.IGNORECASE):
            source = _text(eq.get("source")) or next((t for t in (_text(eq.get(k)) for k in _EQ_SOURCE_KEYS) if t), "")
            if _derivation_steps(source) is None and _cites(source, sources)[0]:
                return True
    return False


def empty_references(protocol: dict[str, Any] | None) -> list[str]:
    """The sentence :func:`reference_problem` gives each declared oracle whose ``reference`` is empty: the one judgement
    that needs no list of the quest's sources."""
    # Only the `reference` itself: this judges quests frozen before their sources were kept, and must judge them as it
    # always did (a key read as a reference since then must not take their gap away).
    return [why for _name, why in empty_reference_pairs(protocol)]


def empty_reference_pairs(protocol: dict[str, Any] | None) -> list[tuple[str, str]]:
    """``(name, why)`` for each declared oracle whose ``reference`` key itself is empty (see :func:`empty_references`)."""
    out = []
    for oracle in declared(protocol):
        if not " ".join(str(oracle.get("reference") or "").split()):
            name = str(oracle["name"]).strip()
            out.append((name, f"the check {name!r} does not say where its expected value comes from (its `reference` "
                              "is empty)"))
    return out


#: How an expected value may be sourced, for the sentences a person reads when one is not.
SOURCE_FORMS = (
    "give its `reference` as `derivation: <how the value follows, with at least one equation using =>` (for example "
    "`derivation: integral of S over the domain = 1, because S is normalised`), a source this quest retrieved by its "
    "number in the plan's list of retrieved sources ([2]), an equation of the model behind the numbers (E1), or, for a "
    "second implementation, what code it does not share"
)


def unsourced(protocol: dict[str, Any] | None, sources: list[dict[str, str]]) -> list[tuple[str, str]]:
    """``(name, why)`` for each declared oracle whose expected value has no source a reader can check."""
    out = []
    for oracle in declared(protocol):
        why = reference_problem(oracle, protocol, sources)
        if why:
            out.append((str(oracle["name"]).strip(), why))
    return out


def source_gaps(protocol: dict[str, Any] | None, sources: list[dict[str, str]]) -> list[str]:
    """One sentence per declared oracle whose expected value has no source a reader can check (empty when each has one)."""
    return [why for _name, why in unsourced(protocol, sources)]


def model_notes(protocol: dict[str, Any] | None, sources: list[dict[str, str]]) -> list[str]:
    """What the plan's *Checks already made* says about the model behind the numbers and the kinds of its checks: no
    model, no equations, an equation with no role or no source a reader can check, a check whose kind is none of the six."""
    if not isinstance(protocol, dict):
        return []
    notes: list[str] = []
    model = protocol.get("model")
    if isinstance(model, str) and model.strip():
        notes.append("The model behind the numbers is one sentence: write its core equations too (`equations`), each "
                     "with its source.")
    elif not isinstance(model, dict):
        notes.append(
            "The plan does not say what model produces the numbers (`model` in the protocol: what it is, what it assumes, "
            "where it holds, and its equations, each with its source). Without it nobody can tell whether a wrong number "
            "comes from the model or from the code."
        )
    else:
        view = model_view(model) or {}
        if not view.get("summary"):
            notes.append("The model behind the numbers does not say, in a sentence, what model produces them (`summary`).")
        if not view.get("assumptions"):
            notes.append("The model behind the numbers does not say what it assumes (`assumptions`).")
        equations = view.get("equations") or []
        if not equations:
            notes.append("The model behind the numbers lists no equation: write its core equations, each with its source.")
        for eq in equations:
            eid = str(eq.get("id") or "?")
            if str(eq.get("role") or "") not in ("generates", "analyses"):
                notes.append(
                    f"Equation {eid} does not say its role: `generates` (it produces the data, in the simulation code) or "
                    "`analyses` (it is used on the results, in the analysis code)."
                )
            why = equation_problem(eq, sources)
            if why:
                notes.append(why[0].upper() + why[1:] + ".")
    for oracle in declared(protocol):
        if kind_of(oracle) is None:
            written = kind_written(oracle)
            notes.append(
                f"The check {str(oracle['name']).strip()!r} "
                + (f"has the kind {written!r}, which is none of the six" if written else "does not say its kind")
                + ": " + ", ".join(KINDS.values()) + "."
            )
    return notes


def unjudgeable(oracles: list[dict[str, Any]]) -> list[str]:
    """The declared oracles the engine cannot judge, one sentence each: they fix no numeric ``expected`` and ``tolerance``."""
    out: list[str] = []
    for oracle in oracles:
        expected, limit, mode = limit_of(oracle)
        name = str(oracle["name"]).strip()
        if limit is None and expected is not None and mode == "relative":
            out.append(f"the oracle {name!r} has a relative tolerance around an expected value of 0 (use an absolute tolerance)")
        elif limit is None:
            out.append(
                f"the oracle {name!r} fixes no numeric `expected` and `tolerance` in the protocol, so the engine cannot judge it "
                "(the script's own pass/fail is not evidence)"
            )
    return out


def _fold_name(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()


def _no_numbers_why(oracle: dict[str, Any]) -> str:
    """Why a check fixes no number FI can judge it by, from what the plan leaves out of it."""
    expected, _limit, mode = limit_of(oracle)
    if expected is not None and mode == "relative" and _num(oracle.get("tolerance")) is not None:
        return "its tolerance is relative around an expected value of 0, so it allows nothing"
    if (tolerance := _num(oracle.get("tolerance"))) is not None and tolerance < 0:
        return "its tolerance is negative, so it allows nothing"
    missing = [words for key, words in (("expected", "expected value"), ("tolerance", "tolerance"),
                                        ("case", "case"), ("measure", "measure"))
               if (_num(oracle.get(key)) is None if key in ("expected", "tolerance")
                   else not (oracle.get(key) if key == "case" else str(oracle.get(key) or "").strip()))]
    listed = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " or " + missing[-1]
    return f"the plan gives it no {listed}, so it names no number FI can judge it by"


def judgeable(oracles: list[dict[str, Any]], *, ask: bool = False,
              fi_numbers: Any = ()) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """``(the checks to measure and judge, {name: why} for the checks set aside)``: a check that fixes no number FI can
    judge it by (:func:`unjudgeable`) checks nothing, so it is set aside and every other check is still measured and
    judged; one such check never silences the rest. When no check has numbers, only a check whose numbers are FI's own
    (``fi_numbers``) is set aside: for the others the caller's own path for a plan with no number to judge by (ask the
    plan, else "not judged") is unchanged.

    ``ask``: the plan can still be asked for the numbers (before the freeze, with asks left). Then only a check whose
    numbers are FI's own is set aside without asking (``fi_numbers``: the folded names of the checks FI writes the
    numbers of, one per commission known value; core/known_values.py ``check_names``): FI writes every part of such a
    check the ask admits, so no answer to it can complete one. The plan's own checks are kept, for the caller to ask.

    A check under a name another check shares (compared without case, as :func:`duplicate_names` compares) is never
    set aside: every record names a check by its name, so the two
    could not be told apart, and the caller's guard against a duplicate name has to see both."""
    complete = [o for o in oracles if not unjudgeable([o])]
    own = {_fold_name(n) for n in fi_numbers or ()}
    keys = [str(o.get("name") or "").strip().lower() for o in oracles]  # as :func:`duplicate_names` compares names
    # With no complete check the caller's own path decides (ask the plan, else "not judged"), except for a check whose
    # numbers are FI's own: no answer can complete it, so it is set aside here whether or not another check has numbers.
    set_aside = [bool(unjudgeable([o])) and keys.count(key) == 1 and (not ask or _fold_name(o.get("name")) in own)
                 and (bool(complete) or _fold_name(o.get("name")) in own)
                 for o, key in zip(oracles, keys)]
    return ([o for o, out in zip(oracles, set_aside) if not out],
            {str(o["name"]).strip(): _no_numbers_why(o) for o, out in zip(oracles, set_aside) if out})


def computable(oracles: list[dict[str, Any]], protocol: Any = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """``(the checks FI can compute, {name: why} for those it cannot)``. A check whose `measure` is a formula FI cannot
    read (:func:`core.oracle_forms.unreadable_measure`, decided from the plan alone) has no number FI could compute
    whatever the code returns: it is the plan's to fix, so it is not run and never counted against the code. Every
    other check is kept, including one whose readable measure names a value the simulation does not return (that one is
    the code's). ``protocol``: the plan the checks are of; with it, a check whose case names settings the study does not run
    (:func:`settings_problem`) is left out the same way."""
    from . import oracle_forms as _forms  # a late import: core.oracle_forms imports this module

    kept: list[dict[str, Any]] = []
    left: dict[str, str] = {}
    for oracle in oracles:
        why = _forms.unreadable_measure(oracle)
        if why is None and (where := settings_problem(oracle, protocol)) is not None:
            left[str(oracle["name"]).strip()] = f"FI cannot tell at which settings to measure it: {where}"
        elif why is None:
            kept.append(oracle)
        else:
            left[str(oracle["name"]).strip()] = (
                f"FI cannot compute its number: its measure `{str(oracle.get('measure')).strip()}` cannot be read ({why})")
    return kept, left


def mc_of(check: Any) -> dict[str, Any] | None:
    """The record of the trials a check was decided on (core/mc_error.py), when it has one with a verdict."""
    mc = check.get("mc") if isinstance(check, dict) else None
    return mc if isinstance(mc, dict) and mc.get("verdict") in ("pass", "fail", "undecided", "partial") else None


def judged(oracles: list[dict[str, Any]], reported: dict[str, Any] | None) -> list[dict[str, Any]]:
    """What the engine made of each declared oracle: its value as the script reported it, what the protocol expects and allows,
    and the verdict computed here. For the record in ``needs/ORACLE_CHECK.json``.

    A check FI decided on many trials (core/mc_error.py) carries ``mc`` and the verdict those trials gave: a pass only
    when three standard errors fit inside the tolerance, and ``passed_by_engine: None`` with ``undecided: True`` when
    the trials could not decide it (never a pass, never counted as validation)."""
    checks = (reported or {}).get("checks")
    by_name = {str(c.get("name") or "").strip().lower(): c for c in checks if isinstance(c, dict)} if isinstance(checks, list) else {}
    out: list[dict[str, Any]] = []
    for oracle in oracles:
        name = str(oracle["name"]).strip()
        check = by_name.get(name.lower())
        expected, limit, mode = limit_of(oracle)
        value = _num(check.get("value")) if check else None
        verdict = None if (value is None or limit is None) else abs(value - expected) <= limit  # type: ignore[operator]
        mc = mc_of(check)
        undecided = False
        if mc is not None and verdict is not None:
            said = mc.get("verdict")
            if said == "undecided":
                verdict, undecided = None, True
            elif said == "fail":
                verdict = False
            # "pass" stands only when the number itself is inside the tolerance too
        out.append({
            "name": name, "value": value, "expected": expected, "tolerance": oracle.get("tolerance"), "mode": mode,
            "limit": limit, "passed_by_engine": verdict, "script_said": (check or {}).get("passed"),
            **({"unread": list(check["unread"]), **({"defaults": list(check["defaults"])} if check.get("defaults") else {})}
               if check and check.get("unread") else {}),
            "measured_by": "engine" if (reported or {}).get("engine_measured") and (check or {}).get("measured_by") == "engine" else "script",
            **({"settings": dict(check["settings"])} if check and isinstance(check.get("settings"), dict) else {}),
            **({"mc": mc} if mc else {}), **({"undecided": True} if undecided else {}),
            # "partial" counts as a pass for stop and repair (passed_by_engine stays True) but is kept apart so a record
            # of what was checked can say it was not every trial (partial_checks).
            **({"partial": {"judged": int(mc.get("judged") or 0), "planned": int(mc.get("planned") or 0)}}
               if mc is not None and mc.get("verdict") == "partial" and verdict is True else {}),
        })
    return out


#: What a verdict re-made on the main run's own trials says it was judged on (``mc.judged_on``; :func:`rejudge_on_delivered`).
DELIVERED_RUN = "the delivered run"


#: The parts of a protocol that define what one trial is, besides the setting it runs at.
_TRIAL_BASIS_KEYS = ("in_each_run", "constants", "thresholds", "shared_draws", "seed_policy")


def trial_basis(protocol: dict[str, Any] | None) -> str:
    """One hash of everything in the protocol that defines a trial apart from its setting: the full list of values compared
    inside each run (``in_each_run``), the constants, the thresholds, whether trials share draws and the seed policy. The
    gate keeps it in each entry it goes on with, so a delivered run is read as the same trials only when it is unchanged."""
    import hashlib

    basis = {k: protocol.get(k) for k in _TRIAL_BASIS_KEYS} if isinstance(protocol, dict) else {}
    return hashlib.sha256(json.dumps(basis, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _same_setting(a: Any, b: Any) -> bool:
    """Whether two settings name the same values (numbers compared as numbers: ``200`` and ``200.0`` are one value)."""
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
        return False
    for k, v in a.items():
        w = b[k]
        if _num(v) is not None and _num(w) is not None and not isinstance(v, bool) and not isinstance(w, bool):
            if _num(v) != _num(w):
                return False
        elif v != w:
            return False
    return True


def case_names_cell(protocol: dict[str, Any] | None, case: Any, cell: Any) -> bool:
    """Whether a check's case names this setting of the delivered run. Every key of the cell has the same value in the
    case (numbers compared as numbers), and every other key the case names is one of the protocol's ``constants`` or
    ``thresholds`` at the protocol's own value: FI hands those to the code in every run, so the delivered cells (which
    hold only the grid's settings) and a case that spells them out describe the same trials. A case naming a constant or
    threshold at another value, or a key that is neither, is another setting."""
    if not isinstance(case, dict) or not isinstance(cell, dict) or not cell:
        return False
    protocol = protocol if isinstance(protocol, dict) else {}
    fixed: dict[str, Any] = {}
    for part in ("constants", "thresholds"):
        if isinstance(protocol.get(part), dict):
            fixed.update(protocol[part])
    rest: dict[str, Any] = {}
    for k, v in case.items():
        if k in cell:
            rest[k] = v
        elif k in fixed and _same_setting({k: v}, {k: fixed[k]}):
            continue  # the protocol's own value, which FI hands the code in every run
        else:
            return False
    return _same_setting(cell, rest)


def _delivered_rows(cell: dict[str, Any], names: list[str], whole: bool = True) -> list[dict[str, float]]:
    """The delivered run's trials of one setting as rows of ``names`` (a trial joined across the metrics by FI's own trial
    number, never by position); a trial missing any of the names, or with a number that is not finite, is left out. With
    ``whole`` off, every trial that has any of them, each with the numbers it has (an infinite one too). A name no trial
    returned that is a setting of the cell is the cell's number, as the check itself reads it (core/trial_runner.py
    ``_rows_with_case``)."""
    metrics = cell.get("metrics") if isinstance(cell.get("metrics"), dict) else {}
    held = {n: float(v) for n in names if n not in metrics and isinstance(v := (cell.get("cell") or {}).get(n), (int, float))
            and not isinstance(v, bool)}
    per: list[dict[Any, float]] = []
    names = [n for n in names if n not in held]
    for n in names:
        m = metrics.get(n)
        values = m.get("values") if isinstance(m, dict) else None
        ids = m.get("trials") if isinstance(m, dict) else None
        if not isinstance(values, list) or not isinstance(ids, list) or len(values) != len(ids):
            return []
        per.append({t: float(v) for t, v in zip(ids, values)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                    and (math.isfinite(v) if whole else not math.isnan(v))})
    kept = sorted((set.intersection if whole else set.union)(*(set(p) for p in per))) if per else []
    return [{**held, **{n: p[t] for n, p in zip(names, per) if t in p}} for t in kept]


def _delivered_answer(here: list[dict[str, Any]], mc: dict[str, Any], names: list[str], measure: str, expected: float,
                      limit: float, statistic: Any) -> dict[str, Any] | None:
    """What the delivered run's trials of one setting of a check (``here``: the cells its case names) make of it: ``value``,
    the verdict (``said``), its record (``mc``) and what the trials ``returned`` on average. ``None`` when they cannot judge
    it: not exactly one cell, a failed trial or one whose numbers the check cannot stand on, no more trials with a value
    than the check was last judged on (``mc``), or fewer than a check needs for one that had no time at some of its
    settings. A trial that ran to the end without a value is not a failed trial (core/mc_error.py): the record says how
    many there are. ``statistic``: rows -> :func:`core.mc_error.statistic`."""
    from . import mc_error as _mc

    if len(here) != 1 or int(here[0].get("failed") or 0):
        return None
    rows = _delivered_rows(here[0], names, whole=False)
    stat = statistic(rows) if rows else None
    if stat is None or stat.get("value") is None or _mc.unusable(rows, measure, stat["on"]):
        return None
    if stat["trials"] <= int(mc.get("trials") or 0) or (mc.get("read_as") == "settings" and stat["trials"] < _mc.MIN_TRIALS):
        return None
    said = _mc.mean_verdict(stat, expected, limit)
    stat["dropped"] = max(int(here[0].get("ok") or 0) - int(stat.get("trials") or 0), 0)
    new = _mc.record(stat, read_as="mean", verdict=said or "undecided", why="" if said else "delivered", failed=0,
                     started=int(here[0].get("planned") or len(rows)), judged_on=DELIVERED_RUN)
    return {"value": float(stat["value"]), "said": said, "mc": new, "returned": _delivered_means(here[0], len(rows))}


def _delivered_means(cell: dict[str, Any], n: int) -> dict[str, float]:
    """What the delivered run's trials of one setting returned on average, for a check judged on ``n`` of them. Only the
    delivered measurement stays: what the gate's side run returned is replaced, not mixed in. Every metric is averaged
    over the same joined trials the check is judged on."""
    every = _delivered_rows(cell, sorted(k for k in (cell.get("metrics") or {}) if isinstance(k, str)))
    if every and len(every) == n:
        returned = {k: math.fsum(r[k] for r in every) / len(every) for k in every[0]}
    else:  # a metric FI cannot join by trial number: each metric averaged over its own values, as before
        returned = {}
        for k, m in (cell.get("metrics") or {}).items():
            vals = [float(v) for v in (m.get("values") if isinstance(m, dict) else None) or []
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
            if vals:
                returned[k] = math.fsum(vals) / len(vals)
    returned["n_trials"] = float(n)
    return returned


def _main_run_at(cell: dict[str, Any], oracle: dict[str, Any], expected: float, limit: float, means: Any, proportions: Any,
                 repeated: bool | None) -> dict[str, Any] | None:
    """What the main run's trials of one setting (``cell``) say of a check, by the rule the gate judges it by: ``said``
    (``"pass"``, ``"fail"``, ``None``: they do not settle it), ``value``, ``trials``, ``mc`` (``None`` for a study with no
    randomness, whose one number has no error) and ``returned``. A mean is judged by :func:`core.mc_error.mean_verdict`,
    a rule of every trial by its worst trial, the one number of a study that repeats nothing by the tolerance alone. Trials
    that failed or whose numbers the check cannot stand on (``lost``, :func:`core.mc_error.unusable`) never leave a pass,
    and settle nothing when they are more than the share FI calls a fault; those that ran to the end without a value are
    not failed trials, and the record says how many there are (core/mc_error.py).
    ``trials`` are the trials with a value, ``finished`` all that ran to the end. ``None`` when the trials do not hold
    every name the measure reads."""
    from . import mc_error as _mc

    measure = case_of(oracle)[1]  # type: ignore[index]
    names = [measure] if measure in (cell.get("metrics") or {}) else _mc.measure_names(measure)
    rows = _delivered_rows(cell, names, whole=False) if names else []
    if not rows:
        return None
    finished = max(int(cell.get("ok") or 0), len(rows))
    started = finished + int(cell.get("failed") or 0)
    if _mc.reads_a_mean(oracle):
        stat = _mc.statistic(rows, measure, means, expected, limit, proportions, repeated=repeated)
        if stat is None or stat.get("value") is None:
            return None
        value, returned = float(stat["value"]), _delivered_means(cell, len(rows))
        used, read_as = int(stat.get("trials") or 0), "mean"
        said = _mc.mean_verdict(stat, expected, limit)
        if repeated is False and not stat.get("varies"):  # nothing random: the number is the setting's, whatever the count
            said = "pass" if abs(value - expected) <= limit else "fail"
    else:
        values = _mc.per_trial_values(rows, measure)
        at = _mc.worst(values, expected)
        if at is None:
            return None
        value, returned = float(values[at]), dict(rows[at])  # type: ignore[arg-type]
        used, read_as = sum(1 for v in values if v is not None), "every_trial"
        stat = {"trials": used, "on": "trials",
                "varies": any(v != values[at] for v in values if v is not None)}
        said = "pass" if abs(value - expected) <= limit else "fail"
    lost = started - finished + len(_mc.unusable(rows, measure, stat["on"]))
    if said == "fail" and abs(value - expected) <= limit:
        said = None
    if lost and (said == "pass" or lost / started > _mc.FAULT_SHARE):
        said = None
    mc = None if repeated is False and not stat.get("varies") else _mc.record(
        {**stat, "dropped": started - lost - used}, read_as=read_as, verdict=said or "undecided",
        why="" if said else "delivered", failed=lost, started=started,
        judged_on=DELIVERED_RUN)
    return {"value": value, "said": said, "mc": mc, "returned": returned, "trials": used, "finished": finished, "lost": lost}


def _several_names(oracle: dict[str, Any], protocol: Any) -> list[str]:
    """The settings that tell a check's :func:`readings_of` apart: those its case gives several values."""
    from . import in_run as _in_run
    from . import trial_runner as _trials  # late imports: both import this module

    inside = _in_run.of_study(protocol)
    at = _trials.readings(inside, case_of(oracle)[0], case_of(oracle)[1]) if inside else [{}]  # type: ignore[index]
    return [*several_values(oracle, protocol), *(at[0] if len(at) > 1 else ())]


def _main_run_says(oracle: dict[str, Any], protocol: dict[str, Any] | None, cells: list[dict[str, Any]],
                   repeated: bool | None) -> dict[str, Any] | None:
    """What the main run's own trials say of a check, over every setting it is measured at (:func:`settings_of`): the answer
    (:func:`_main_run_at`) of the setting that says most against it, with ``settings`` when there are several and ``fewest``,
    the trials run to the end at the setting with the fewest. A miss at one setting the run holds is a miss; ``"pass"`` needs every setting,
    each delivered and met. ``None`` when the run holds none of them (a case at another numerical setting is no setting of
    the run) or the check has no numbers."""
    from . import mc_error as _mc
    from .optimise import complete_case  # a late import: core.optimise imports this module

    expected, limit, _mode = limit_of(oracle)
    if case_of(oracle) is None or expected is None or limit is None:
        return None
    means, proportions = _mc.mean_names(protocol), _mc.proportion_names(protocol)
    at = readings_of(oracle, protocol)
    found: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for case in at:
        here = [c for c in cells if case_names_cell(protocol, complete_case(protocol, case), c["cell"])]
        got = _main_run_at(here[0], oracle, expected, limit, means, proportions, repeated) if len(here) == 1 else None
        if got is not None:
            found.append((case, got))
    if not found:
        return None
    rank = {"pass": 0, None: 1, "fail": 2}
    case, worst = max(found, key=lambda f: (rank[f[1]["said"]], abs(f[1]["value"] - expected)))
    said = None if worst["said"] == "pass" and len(found) < len(at) else worst["said"]
    several = _several_names(oracle, protocol)
    return {**worst, "said": said, "fewest": min(f[1]["finished"] for f in found), **({"settings": {
        "count": len(at), "measured": len(found), "met": sum(1 for f in found if f[1]["said"] == "pass"),
        "at": {k: case[k] for k in several}}} if several else {})}


def main_run_words(check: Any, *, error: bool = True) -> str:
    """How a known-answer check came out before the run and on the main run's own trials, when the two are told apart
    (``before_run`` and ``main_run`` of its record or of its entry among the checks the study went on with,
    :func:`rejudge_on_delivered`): ``met on the 80 trials before the run (0.58) but not met on the 300 trials of the main
    run``; when the main run's own error still reaches the tolerance (:func:`_outside_the_band_it_was_met_on`) that is said
    too, unless ``error`` is off. ``""`` for any other check."""
    main = check.get("main_run") if isinstance(check, dict) else None
    if not isinstance(main, dict):
        return ""

    def trials(n: Any, where: str, alone: str) -> str:
        return f"on the {int(n)} trials {where}" if isinstance(n, int) and n > 1 else alone

    before = check.get("before_run")
    if not isinstance(before, dict):  # the main run's trials lie outside the tolerance and do not settle it
        return (f"met before the run; the main run's {int(main.get('trials') or 0)} trials give {_fmt(main.get('value'))}, "
                "outside the tolerance, and do not settle it")
    first, then = ("met" if passed else "not met" for passed in (before.get("passed"), not before.get("passed")))
    return (f"{first} {trials(before.get('trials'), 'before the run', 'before the run')} ({_fmt(before.get('value'))}) but "
            f"{then} {trials(main.get('trials'), 'of the main run', 'in the main run')}"
            + (f", whose own error (three standard errors, ±{fmt_digits(band, 2)}) still reaches the tolerance"
               if error and main.get("settled") is False and (band := _num(main.get("band"))) is not None else ""))


def missed_on_main_run(check: Any) -> bool:
    """Whether a check (its record, or its entry among the checks the study went on with) was met before the run and is not
    met on the main run's own trials: a result of the study itself does not reproduce its known value."""
    before = check.get("before_run") if isinstance(check, dict) else None
    return isinstance(before, dict) and before.get("passed") is True


def _outside_the_band_it_was_met_on(j: dict[str, Any], says: dict[str, Any]) -> bool:
    """Whether the main run's number (``says``) overturns a mean check met before the run (``j``) although its own Monte Carlo
    band still reaches the tolerance: it lies outside the tolerance, and farther from the number the check was met on than
    the band (three standard errors) that check was met with, on more trials than that check had and none lost. A check is
    met only when that band fits inside the tolerance, so had its error been right, a correct simulation would land outside
    the tolerance on more trials less than 3 times in 1000: the first sample was too small to show the spread (a rare
    outcome it did not hold), and what it was met on does not stand against the trials the study reports. It is a finding
    about the first sample, so a correct simulation can meet it too: rarely, but in a few of 100 when an outcome rarer than
    one trial in a hundred carries most of the tolerance, or the true number lies at its edge. So every sentence about such a
    miss says that the main run's own error still reaches the tolerance (:func:`main_run_words`). Only at the one setting
    both were measured at."""
    mc = mc_of(j) or {}
    met_on, band, expected, limit = (_num(x) for x in (j.get("value"), mc.get("band"), j.get("expected"), j.get("limit")))
    if (mc.get("verdict") != "pass" or mc.get("read_as") != "mean" or met_on is None or band is None or expected is None
            or limit is None or says.get("lost") or (j.get("settings") or {}).get("at") != (says.get("settings") or {}).get("at")):
        return False
    return (says["trials"] > int(mc.get("trials") or 0) and abs(says["value"] - expected) > limit
            and abs(says["value"] - met_on) > band)


def _main_run_verdict(j: dict[str, Any], oracle: dict[str, Any], says: dict[str, Any], repeated: bool | None) -> str:
    """What the main run (``says``, :func:`_main_run_says`) changes of a check already judged met or not met (``j``):
    ``"miss"``, ``"met"``, ``"whole"`` (a rule met on part of its trials now holds on at least as many as were planned),
    ``"open"`` (outside the tolerance, not settled) or ``""``: nothing. The clear miss of a check met before needs no more
    trials than the gate had, since these are the trials the study reports; it is clear by the main run's own Monte Carlo
    band, or by the band the check was met on (:func:`_outside_the_band_it_was_met_on`). A check not met before is met only
    on more trials, and a rule of every trial broken once stays broken."""
    from . import mc_error as _mc

    passed, said, mc, before = j.get("passed_by_engine"), says["said"], mc_of(j) or {}, j.get("before_run")
    if said is None and passed is True and before is None and _outside_the_band_it_was_met_on(j, says):
        return "miss"
    if said == "fail":
        same = j.get("value") == says["value"] and (j.get("main_run") or {}).get("trials") == says["trials"]
        return "miss" if passed is True or (missed_on_main_run(j) and not same) else ""
    if said == "pass":
        if passed is not True:
            return "met" if isinstance(before, dict) or (_mc.reads_a_mean(oracle) and (
                repeated is False or says["trials"] > int(mc.get("trials") or 0))) else ""
        part = j.get("partial")
        return "whole" if isinstance(part, dict) and says["fewest"] >= int(part.get("planned") or 0) else ""
    expected, limit = _num(j.get("expected")), _num(j.get("limit"))
    outside = (expected is not None and limit is not None and abs(says["value"] - expected) > limit
               and says["trials"] >= _mc.MIN_TRIALS)  # fewer than a check needs say nothing of it
    kept = {"trials": says["trials"], "value": says["value"], "settled": False}
    return "open" if passed is True and before is None and outside and j.get("main_run") != kept else ""


def rejudge_on_delivered(record: Any, trials: Any, protocol: dict[str, Any] | None, version: str,
                         design: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """``(record, decided, reworded)``: ``needs/ORACLE_CHECK.json`` with each check that the trials of the gate could not
    decide for lack of time (``mc.why == "time"``), or that an earlier delivered run could not decide either
    (``mc.why == "delivered"``), judged again on the delivered run's own trials (``trials``: ``raw/trials.json``), and each
    check it had decided judged there too; the
    names of the checks now decided; and the names of the checks those trials still leave not decided, whose record now
    says so on the delivered run's trials. ``(None, [], [])`` when nothing changes. The record given is not changed.

    **A check the gate had decided** (met or not met) is judged again whatever it said, when the delivered run holds its
    setting and the numbers its measure reads (:func:`_main_run_says`): the delivered trials are the study's results, so a
    check met on the gate's trials and clearly not met on them (:func:`_main_run_verdict`) is a known value the study does
    not reproduce (a real study: met on 80 trials that happened to hold none of the rare small outcomes, missed on the 300
    it reported). Its
    record keeps both (``before_run``, ``main_run``), it joins the checks the quest went on with, and the status becomes
    ``went_on_failing`` (``warned`` stays): no stop and no new run. Trials that do not settle it leave the earlier verdict
    with its own trial count; when their number lies outside the tolerance the record says so (``main_run`` with
    ``settled: False``). It asks nothing of the code's version: what the study reports is what is compared.

    **A check not decided yet** is judged again only when FI can read everything from its own record: the code that measured it is the code
    that ran now (``version`` is the entry's ``script_version``), the check is as it was (its fingerprint), its case names
    exactly one setting of the delivered run (:func:`case_names_cell`), whose trials with a value are more than the check was
    last judged on and none failed, and its measure is a mean of metrics the protocol declares as means. The verdict is the one
    the gate would have given on those trials (:func:`core.mc_error.statistic`, :func:`core.mc_error.mean_verdict`). A
    check still not decided stays not decided, recorded on the delivered trials with why ``delivered`` (its count and its
    words replace the side run's everywhere they are kept); a check that was undecided for another reason is not touched.
    A pass leaves the list of checks the quest went on with; a fail stays in it as a failure; the quest's status becomes
    ``ok`` when nothing is left in it. A check measured at several settings (:func:`settings_of`) is judged again only when
    every one of them is a setting of the delivered run, each on its own trials there, and is again the setting that says
    most against it: met only when all are.

    The trials must be the same trials: the entry's ``trial_basis`` (kept by the gate, :func:`trial_basis`) must equal the
    delivered run's. An entry with none (a record written before the gate kept it) is never judged again. A fail on the
    delivered run is recorded and disclosed as it stands, with no second look at fresh trials: the gate's confirming look
    guards against a small first sample, and the delivered run is the full sample."""
    import copy

    from . import accepted_checks as _accepted
    from . import mc_error as _mc
    from . import oracle_triage as _triage  # a late import: core.oracle_triage imports this module
    from .optimise import complete_case  # a late import: core.optimise imports this module

    status = record.get("status") if isinstance(record, dict) else None
    if status not in ("ok", "warned", _accepted.WENT_ON) or not isinstance(trials, dict):
        return None, [], []
    attempts = record.get("attempts")
    last = attempts[-1] if isinstance(attempts, list) and attempts and isinstance(attempts[-1], dict) else None
    cells = [c for c in trials.get("cells") or [] if isinstance(c, dict) and isinstance(c.get("cell"), dict)]
    if last is None or not cells:
        return None, [], []
    named = {str(o["name"]).strip().lower(): o for o in declared(protocol)}
    means, proportions = _mc.mean_names(protocol), _mc.proportion_names(protocol)
    repeated = _mc.repeats_trials(protocol, design)  # the design's own words count (``design`` None: a quest with no plan.md)
    out = copy.deepcopy(record)
    out_last = out["attempts"][-1]
    entries = {str(e.get("name") or "").strip().lower(): e for e in out.get("went_on") or [] if isinstance(e, dict)}
    done: list[str] = []
    reworded: list[str] = []
    noted = False
    prints = record.get("fingerprints") if isinstance(record.get("fingerprints"), dict) else {}
    for j in out_last.get("judged") or []:
        mc = mc_of(j)
        name = str(j.get("name") or "").strip()
        oracle, entry = named.get(name.lower()), entries.get(name.lower())
        if isinstance(j.get("passed_by_engine"), bool) and _num(j.get("value")) is not None:
            # Judged met or not met by the gate, on the check as the protocol still has it.
            if (oracle is None or prints.get(name, _triage.fingerprint(oracle)) != _triage.fingerprint(oracle)
                    or limit_of(oracle)[:2] != (_num(j.get("expected")), _num(j.get("limit")))):
                continue
            says = _main_run_says(oracle, protocol, cells, repeated)
            change = _main_run_verdict(j, oracle, says, repeated) if says is not None else ""
            if change == "open":
                j["main_run"] = {"trials": says["trials"], "value": says["value"], "settled": False}
                noted = True
            elif change:
                _take_main_run(out, out_last, j, oracle, says, change, version, protocol)
                done.append(name)
            continue
        if (status != _accepted.WENT_ON or not j.get("undecided") or mc is None or mc.get("verdict") != "undecided"
                or mc.get("why") not in ("time", "delivered")
                or mc.get("read_as") not in ("mean", "settings") or oracle is None or entry is None or not entry.get("undecided")):
            continue
        if entry.get("script_version") != version or entry.get("fingerprint") != _accepted.fingerprint(oracle):
            continue
        if not entry.get("trial_basis") or entry.get("trial_basis") != trial_basis(protocol):
            continue  # FI keeps nothing showing the delivered run's trials are the ones the gate measured
        own = case_of(oracle)
        expected, limit, _mode = limit_of(oracle)
        if own is None or expected is None or limit is None or not _mc.reads_a_mean(oracle):
            continue
        measure = own[1]
        names = _mc.measure_names(measure)
        if not names or not all(n in means for n in names):
            continue
        # Every setting the check is measured at (one for almost every check), each on its own delivered trials.
        found = [_delivered_answer([c for c in cells if case_names_cell(protocol, complete_case(protocol, at), c["cell"])],
                                   mc, names, measure, expected, limit,
                                   lambda rows: _mc.statistic(rows, measure, means, expected, limit, proportions, repeated=repeated))
                 for at in readings_of(oracle, protocol)]
        if not found or any(f is None for f in found):
            continue
        # The setting that says most against the check: one that fails, else one not decided, else the farthest.
        against = [(0 if f["said"] == "pass" and abs(f["value"] - expected) <= limit else 1 if f["said"] is None else 2,
                    abs(f["value"] - expected)) for f in found]
        worst = against.index(max(against))
        value, said, new, returned = (found[worst][k] for k in ("value", "said", "mc", "returned"))
        cases = readings_of(oracle, protocol)
        several = _several_names(oracle, protocol)
        settings = {"settings": {
            "count": len(found), "measured": len(found), "met": sum(1 for rank, _gap in against if rank == 0),
            "at": {k: cases[worst][k] for k in several}}} if several else {}
        j.update(settings)
        words = how_measured({**j, "mc": new})
        for c in out_last.get("checks") or []:
            if isinstance(c, dict) and str(c.get("name") or "").strip().lower() == name.lower():
                c.update(value=value, mc=new, returned=returned, **settings)
        stale = f"the oracle {name!r} "
        if said is None:
            # Still not decided on the delivered trials: the check stays not decided and set aside, and every copy of
            # its words now names the delivered run's trials, never the side run's count or its "time" reason.
            j.update(value=value, mc=new, judged_on=DELIVERED_RUN)
            how, why_not = words, _mc.undecided_words(new, limit)
            for holder in (out, out_last):
                holder["problems"] = [p for p in holder.get("problems") or [] if not str(p).startswith(stale)]
                holder["problems"].append(
                    f"the oracle {name!r} was not decided: FI measured {_fmt(value)} ({how}), the protocol expects "
                    f"{_fmt(expected)} within {_fmt(limit)}; {why_not}, so the result is not validated against it")
            entry.update(measured=value, mc_words=how, undecided=True, undecided_words=why_not)
            # The look of the trials and the reason it is set aside, as the gate words them (oracle_triage.trials_entry).
            row = _triage.trials_entry(oracle, j)
            out_last["triage"] = [row if isinstance(t, dict) and t.get("check") == name and t.get("kind") == "trials"
                                  else t for t in out_last.get("triage") or []]
            if isinstance(out.get("set_aside"), dict) and name in out["set_aside"]:
                out["set_aside"][name] = row["cause"]["text"]
            reworded.append(name)
            continue
        passed = said == "pass" and abs(value - expected) <= limit
        j.update(value=value, mc=new, passed_by_engine=passed, judged_on=DELIVERED_RUN)
        j.pop("undecided", None)
        for holder in (out, out_last):
            holder["problems"] = [p for p in holder.get("problems") or [] if not str(p).startswith(stale)]
            if not passed:
                holder["problems"].append(
                    f"the oracle {name!r} failed on the delivered run: FI measured {_fmt(value)} ({words}), the "
                    f"protocol expects {_fmt(expected)} within {_fmt(limit)}")
        out_last["triage"] = [t for t in out_last.get("triage") or []
                              if not (isinstance(t, dict) and t.get("check") == name and t.get("kind") == "trials")]
        if isinstance(out.get("set_aside"), dict):
            out["set_aside"].pop(name, None)
        if passed:
            out["went_on"] = [e for e in out["went_on"] if e is not entry]
        else:
            for k in ("undecided", "undecided_words"):
                entry.pop(k, None)
            entry.update(measured=value, mc_words=words)
        done.append(name)
    if not done and not reworded and not noted:
        return None, [], []
    if not out.get("set_aside"):
        out.pop("set_aside", None)
    if out.get("went_on"):
        out["status"] = _accepted.WENT_ON
        out["summary"] = "; ".join(_accepted.gap(e) for e in out["went_on"])
    elif status == "warned" and out.get("problems"):
        pass  # the gate only warns: its problems are the record of what is not met
    else:  # every check the quest went on with is now a pass on the delivered run: nothing is left to go on with
        for k in ("went_on", "summary", "explained", "set_aside"):
            out.pop(k, None)
        out["status"] = "ok"
    return out, done, reworded


def _take_main_run(out: dict[str, Any], out_last: dict[str, Any], j: dict[str, Any], oracle: dict[str, Any],
                   says: dict[str, Any], change: str, version: str, protocol: dict[str, Any] | None) -> None:
    """Write what the main run says of a check the gate had decided (``change``: :func:`_main_run_verdict`) into every copy of
    its verdict in the record (``out``, its last attempt ``out_last``, the judged entry ``j``), so whoever reads the record
    after the run reads one verdict: the number and trials it is now judged on, what it was before the run, its problem
    sentence, and its place among the checks the quest went on with."""
    from . import accepted_checks as _accepted

    name, mc = str(j.get("name") or "").strip(), mc_of(j) or {}
    before = j.get("before_run") or {"value": j.get("value"), "passed": j["passed_by_engine"],
                                     "trials": int(mc.get("judged") or mc.get("trials") or 0) or None}
    passed = change != "miss"
    j.update(value=says["value"], passed_by_engine=passed, judged_on=DELIVERED_RUN)
    for k in ("partial", "disputed_expected", "disputed_by", "before_run", "main_run"):
        j.pop(k, None)
    if before["passed"] is not passed:
        settled = says["said"] is not None  # else a miss by the band it was met on: the main run's own error is said too
        j.update(before_run=before, main_run={"trials": says["trials"], "value": says["value"], "settled": settled,
                                              **({} if settled else {"band": (says.get("mc") or {}).get("band")})})
    for holder in [j, *(c for c in out_last.get("checks") or []
                        if isinstance(c, dict) and str(c.get("name") or "").strip().lower() == name.lower())]:
        holder["value"] = says["value"]
        holder.pop("mc", None)
        holder.update({k: says[k] for k in ("mc", "settings") if says.get(k)})
        if change == "miss" and says["said"] is None:  # clear by the band it was met on, which the record says
            holder["mc"] = {**says["mc"], "verdict": "fail", "why": "", "outside_band_of": "the check before the run"}
        if holder is not j:
            holder["returned"] = says["returned"]
    about = tuple(f"the {what} {name!r} " for what in ("oracle", "known-answer check"))
    for holder in (out, out_last):
        holder["problems"] = [p for p in holder.get("problems") or [] if not str(p).startswith(about)]
        if not passed:
            expected, limit, _mode = limit_of(oracle)
            holder["problems"].append(
                f"the known-answer check {name!r} was {main_run_words(j, error=False)}: {_fmt(says['value'])} where {_fmt(expected)} "
                f"within {_fmt(limit)} is expected" + (f" ({how})" if (how := settings_words(j)) else "")
                + "; the study's own result does not reproduce this known value")
    rest = [e for e in out.get("went_on") or [] if not (isinstance(e, dict) and str(e.get("name") or "").strip().lower()
                                                        == name.lower())]
    if passed:
        if isinstance(out.get("set_aside"), dict):
            out["set_aside"].pop(name, None)
        if isinstance(out.get("disputed"), list) and not (left := [n for n in out["disputed"] if n != name]):
            out.pop("disputed")
        elif isinstance(out.get("disputed"), list):
            out["disputed"] = left
    elif out.get("status") != "warned":
        for entry in _accepted.offer([], [oracle], [j])[0]:
            words = how_measured({**j, "mc": {k: v for k, v in (j.get("mc") or {}).items() if k != "judged_on"}})
            rest.append({**{k: v for k, v in entry.items() if k != "mc_words"}, **({"mc_words": words} if words else {}),
                         "before_run": before, "main_run": j["main_run"], "judged_on": DELIVERED_RUN,
                         "by": _accepted.AUTOMATIC, "via": _accepted.AUTOMATIC, "script_version": version,
                         "trial_basis": trial_basis(protocol)})
    if rest or "went_on" in out:
        out["went_on"] = rest


def duplicate_names(oracles: list[dict[str, Any]], reported: dict[str, Any] | None = None) -> list[str]:
    """One sentence per name that two checks share (names are compared without case): two declared checks, or two
    values the script reported under one name. A value is matched to its check by name, so one of the two is then judged
    against the other's expected value (a real quest compared an RK4 order of 4.01 with the Euler check's expected 1).
    Said, never a verdict: the record and the card name it."""
    out: list[str] = []
    seen: dict[str, int] = {}
    for oracle in oracles:
        key = str(oracle.get("name") or "").strip().lower()
        seen[key] = seen.get(key, 0) + 1
    out += [f"the plan declares {n} known-answer checks named {name!r}: FI matches a value to its check by name, so it "
            "cannot tell them apart" for name, n in seen.items() if name and n > 1]
    checks = (reported or {}).get("checks") if isinstance(reported, dict) else None
    counted: dict[str, int] = {}
    for check in checks if isinstance(checks, list) else []:
        if isinstance(check, dict):
            key = str(check.get("name") or "").strip().lower()
            counted[key] = counted.get(key, 0) + 1
    out += [f"the script reported {n} values named {name!r}: FI judged only the last one, so one of them may have been "
            "compared with another check's expected value" for name, n in counted.items() if name and n > 1]
    return out


def script_measured(judged_list: list[dict[str, Any]]) -> list[str]:
    """The names of the judged oracles whose value the script reported (not one the engine measured by running the simulation)."""
    return [str(j["name"]) for j in judged_list if j.get("measured_by") != "engine" and j.get("value") is not None]


def engine_passed(judged_list: list[dict[str, Any]]) -> list[str]:
    """The names of the judged oracles the engine measured itself (by running the simulation on the oracle's case), got a
    number for, and passed. An oracle check counts as independent evidence only when this is not empty."""
    return [
        str(j["name"]) for j in judged_list
        if j.get("measured_by") == "engine" and _num(j.get("value")) is not None and j.get("passed_by_engine") is True
        and not j.get("flagged_by_reader")
    ]


def partial_checks(judged_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The judged oracles that passed on every trial judged but not on all planned (time ran out): each is a pass for
    stop and repair, and not a fully checked rule for a record of what was checked."""
    return [j for j in judged_list if j.get("passed_by_engine") is True and isinstance(j.get("partial"), dict)]


def partial_gap_words(j: dict[str, Any]) -> str:
    """One sentence for a partial check, for the evidence gaps and the quality report."""
    p = j.get("partial") or {}
    return (f"the check '{j.get('name')}' passed on {int(p.get('judged') or 0)} of {int(p.get('planned') or 0)} trials; "
            "the rest were not judged in the time allowed, so the rule is not shown to hold in every trial")


def not_passed(judged_list: list[dict[str, Any]]) -> list[str]:
    """The names of the judged oracles that got no verdict or failed (``passed_by_engine`` not ``True``)."""
    return [str(j["name"]) for j in judged_list if j.get("passed_by_engine") is not True or j.get("flagged_by_reader")]


def last_judged(record: Any) -> list[dict[str, Any]]:
    """The engine's verdicts from the last attempt of a ``needs/ORACLE_CHECK.json`` record that let the main run go on
    (``ok``, ``warned``, or ``went_on_failing``: a failed check a person or an exploration went on with); empty for
    anything else."""
    if not isinstance(record, dict) or record.get("status") not in ("ok", "warned", "went_on_failing"):
        return []
    attempts = record.get("attempts")
    last = attempts[-1] if isinstance(attempts, list) and attempts and isinstance(attempts[-1], dict) else {}
    return [j for j in last.get("judged") or [] if isinstance(j, dict) and j.get("name")]


def with_reader_flags(judged_list: list[dict[str, Any]], flagged: dict[str, str]) -> list[dict[str, Any]]:
    """``judged_list`` with each check that the second model's reading of the code flags (``flagged``:
    :func:`core.code_review.flagged_checks`) marked ``flagged_by_reader`` (the finding's words). The marked check is not
    counted as passed anywhere: not as independent evidence, not as a criterion met, and the writer is not told it passed.
    The list given is not changed."""
    if not flagged:
        return judged_list
    by_name = {str(k).strip().lower(): v for k, v in flagged.items()}
    return [{**j, "flagged_by_reader": by_name[str(j.get("name")).strip().lower()]}
            if str(j.get("name")).strip().lower() in by_name else j for j in judged_list]


def not_shown_words(finding: str) -> str:
    """The plain sentence for a check the code reader flags (one place, so the note, the report and the gap agree)."""
    return f"not shown: a second model found that the code that computes this check is flagged ({finding})"


def analysis_note(judged_list: list[dict[str, Any]]) -> str:
    """What the analysis is told about the oracles the engine judged before the main run ('' when there were none).

    A script often re-judges its own oracles in its results with its own copy of each tolerance, and that copy can be
    out of date: in one real quest a person corrected a tolerance in the plan, the engine's check passed under it, and
    the analysis still reported the oracle as failed because the script's results carried the old value."""
    lines = []
    for j in judged_list:
        value, expected, limit = _num(j.get("value")), _num(j.get("expected")), _num(j.get("limit"))
        verdict = {True: "passed", False: "failed"}.get(j.get("passed_by_engine"), "not judged")
        if isinstance(j.get("partial"), dict) and j.get("passed_by_engine") is True:
            p = j["partial"]
            verdict = (f"passed on {int(p.get('judged') or 0)} of {int(p.get('planned') or 0)} trials; the rest were not "
                       "judged in the time allowed (say it was not checked in every trial)")
        if told := main_run_words(j):
            verdict = f"{verdict}: {told}"
            if missed_on_main_run(j):
                verdict = (f"NOT MET on the study's own trials ({told}). The study's result here does not reproduce its known "
                           "value: wherever this number, or a finding that rests on it, is reported, say so in the same "
                           "place, with the known value; never present the difference as a finding of the study without "
                           "saying it, and never say that every check was met")
        verdict += "" if j.get("measured_by") == "engine" else " (the value is the script's own)"
        if j.get("flagged_by_reader"):
            verdict = (not_shown_words(str(j["flagged_by_reader"])) + "; do not say this check passed or that it "
                       "confirms the code, say that it is not shown")
        disputed = _num(j.get("disputed_expected"))
        if disputed is not None and j.get("passed_by_engine") is False:
            who = {"recompute": "FI's own recomputation of it (another model, not shown the measured value) says",
                   "recompute_same_model": "a recomputation by the model that wrote the plan (not shown the measured "
                                           "value; not an independent check) says",
                   "recompute_unsound": "a recomputation whose own working does not add up (not an independent "
                                        "check) says"}.get(str(j.get("disputed_by") or ""),
                                                                                         "a repair says")
            verdict += (
                f"; {who} the expected value the protocol declares is itself wrong and proposes {_fmt(disputed)}, "
                "but nobody has approved that change, so the check counts as failed (say so: the check failed and its "
                "expected value is disputed)"
            )
        mc = mc_of(j)
        if mc:
            from . import mc_error as _mc

            if j.get("undecided"):
                verdict = (f"not decided: {_mc.undecided_words(mc, limit)}; say plainly that this check could not be "
                           "decided at its tolerance and that the result is not validated against it")
        how = "; ".join(w for w in (how_measured(j), own_value_words(j)) if w)
        verdict = (f"{verdict} ({how})" if how else verdict)
        if value is None or expected is None or limit is None:
            lines.append(f"- {j['name']}: {verdict}")
        else:
            lines.append(f"- {j['name']}: measured {_fmt(value)}, expected {_fmt(expected)} within {_fmt(limit)}: {verdict}")
    if not lines:
        return ""
    return (
        "[FI NOTE] Before the main run the engine checked the protocol's oracles against the expected values and "
        "tolerances the protocol fixes" + (", and again on the main run's own trials where that run holds the check's "
                                           "setting" if any(j.get("judged_on") for j in judged_list) else "")
        + ":\n" + "\n".join(lines) + "\n"
        "These verdicts are the ones that count. If the results below also judge these oracles (a pass/fail flag, or the "
        "script's own copy of an expected value or tolerance), that copy can be out of date: use the engine's verdicts "
        "above and do not report the script's own (FI states them in the paper), and do not report an oracle as failed "
        "or passed on the script's word.\n\n"
    )


def problems(oracles: list[dict[str, Any]], reported: dict[str, Any] | None, returncode: int, timed_out: bool = False) -> list[str]:
    """What is wrong with the oracle run, one sentence each; empty when every declared oracle ran and passed."""
    if not oracles:
        return [
            "the protocol declares no oracle, so nothing independent of the script's own numbers checks that they are right "
            "(add `oracles` to the protocol: a special or limiting case with a known answer, an invariant, a symmetry or "
            "scaling law, a convergence rate, a published benchmark value, or a second implementation)"
        ]
    if timed_out:
        return ["the script did not finish the oracle checks in time (run with FI_ORACLE=1: each check must be small and fast)"]
    if reported is None:
        return [
            "the script printed no `ORACLE_JSON:` line when run with FI_ORACLE=1 "
            f"(exit code {returncode}); it must run the declared oracle checks and print one"
        ]
    checks = reported.get("checks")
    checks = checks if isinstance(checks, list) else []
    by_name = {str(c.get("name") or "").strip().lower(): c for c in checks if isinstance(c, dict)}
    out: list[str] = []
    for oracle in oracles:
        name = str(oracle["name"]).strip()
        check = by_name.get(name.lower())
        expected, limit, mode = limit_of(oracle)
        if check is None:
            out.append(f"the declared oracle {name!r} was not checked (the script reported: {', '.join(sorted(by_name)) or 'nothing'})")
        elif limit is None:
            out.append(unjudgeable([oracle])[0])
        elif _num(check.get("value")) is None:
            out.append(f"the oracle {name!r} reported no finite numeric `value` (it reported {check.get('value')!r}): the script measures, the engine judges"
                       + (f"; {unread_words(check['unread'], check.get('defaults') or ())}" if check.get("unread") else ""))
        else:
            from . import mc_error as _mc

            value = _num(check.get("value"))
            mc = mc_of(check)
            said = (mc or {}).get("verdict")
            if said == "undecided" or said == "fail" or abs(value - expected) > limit:  # type: ignore[operator]
                # Who measured it (FI, by running the simulation on the check's case, or the script itself): a person
                # told "the script measured" goes to change the script's oracle(), which FI never read.
                by_fi = bool(reported.get("engine_measured")) and check.get("measured_by") == "engine"
                try:
                    shown, shown_expected = fmt_pair(value, expected, limit)
                except (OverflowError, ValueError):  # showing a number must never stop the check that judges it
                    shown, shown_expected = _fmt(value), _fmt(expected)
                how = how_measured(check)
                measured = (f"{'FI measured' if by_fi else 'the script measured'} {shown}" + (f" ({how})" if how else "")
                            + f", the protocol expects {shown_expected} within {_fmt(limit)} "
                              f"({mode} tolerance {_fmt(_num(oracle.get('tolerance')))})")
                if check.get("unread"):
                    measured += f"; {unread_words(check['unread'], check.get('defaults') or ())}"
                if said == "undecided":
                    out.append(f"the oracle {name!r} was not decided: {measured}; {_mc.undecided_words(mc, limit)}, so "
                               "the result is not validated against it")
                elif (mc or {}).get("why") == "failed_trials":
                    out.append(f"the oracle {name!r} failed: {mc.get('failed_trials')} of {mc.get('started')} trials "  # type: ignore[union-attr]
                               f"on its case failed; {measured}")
                else:
                    out.append(f"the oracle {name!r} failed: {measured}")
            elif check.get("passed") is False:
                out.append(f"the oracle {name!r} is within its tolerance, but the script reports the check as failed itself: find out why")
    if not out and returncode != 0:
        out.append(f"every declared oracle passed, but the script exited with code {returncode}")
    return out


def with_run_problems(run_problems: list[str], found: list[str], oracles: list[dict[str, Any]] | None = None) -> list[str]:
    """``found`` led by the reasons a value could not be measured, without the sentences that only repeat them: a missing
    value or one that is not a number for an oracle a run problem already names (all the oracles that have no case when
    the script's own ``oracle()`` gave nothing), and the non-zero exit / timeout of the run. What is about a value that was
    measured (a failed check) or about another oracle stays."""
    named = " ".join(run_problems)
    covered = [str(o["name"]).strip() for o in (oracles or []) if repr(str(o["name"]).strip()) in named]
    if any(p.startswith("simulate.py's oracle()") for p in run_problems):
        covered += [str(o["name"]).strip() for o in (oracles or []) if case_of(o) is None]

    def repeats(sentence: str) -> bool:
        if "exited with code" in sentence or "did not finish" in sentence:
            return True
        return ("was not checked" in sentence or "no finite numeric" in sentence) and any(repr(n) in sentence for n in covered)

    return list(run_problems) + [f for f in found if not repeats(f)]


def undisputed(found: list[str], disputed: Any) -> list[str]:
    """The problems in ``found`` that a repair may still fix: all but a disputed or set-aside check's value judged
    outside its tolerance or not decided by its trials (named in ``disputed``: a check a repair has called wrong, or one
    FI set aside). A dispute is about the expected value, so any other problem with such a check (not measured, not a
    number, the simulation failing on its case) and a problem that names no oracle (a crash, no ORACLE_JSON line) is
    the script's to fix."""
    heads = tuple(f"the oracle {str(n).strip()!r} {how}:" for n in disputed or [] for how in ("failed", "was not decided"))
    return [f for f in found if not (heads and f.startswith(heads))]


def version_to_put_back(versions: list[dict[str, Any]], last_attempt: int) -> dict[str, Any] | None:
    """The version of the code the repairs should have ended on, when it is not the last: one that passes every check the
    last one passes and at least one more, measured on the same checks (``checks``); the one passing the most, the latest
    of equals. ``None`` when the last measurement (``last_attempt``) is not of ``versions[-1]``, or no version is plainly
    better: one that passes another check in place of one the last passes is a trade FI does not judge."""
    if not versions or versions[-1]["attempt"] != last_attempt:
        return None
    last = versions[-1]
    better = [v for v in versions[:-1] if v["checks"] == last["checks"] and v["passing"] > last["passing"]]
    return max(better, key=lambda v: (len(v["passing"]), v["attempt"])) if better else None


def disputed_failing(judged_list: list[dict[str, Any]], disputed: Any) -> list[str]:
    """The disputed checks among ``judged_list`` whose measured value the engine judged outside the tolerance (a check
    not measured at all is not one: nothing was judged against the disputed expected value)."""
    names = {str(n).strip() for n in disputed or []}
    return [str(j["name"]) for j in judged_list if str(j.get("name")) in names and j.get("passed_by_engine") is False]


#: How the script is checked when FI runs it with FI_ORACLE=1 (one script, no simulation function FI can call).
_SCRIPT_CONTRACT = (
    "The contract: when FI_ORACLE is 1 the script must NOT run its sweep. It MEASURES each declared oracle on a small, fast "
    "case (seconds) and prints ONE line `ORACLE_JSON: {\"checks\": [{\"name\": <the declared name>, \"value\": <the "
    "number it measured>, \"diagnostics\": {...}}, ...]}`, then exits 0. It does NOT decide pass or fail and it does not "
    "state the expected value or the tolerance: the engine judges the value against the `expected` and `tolerance` the "
    "protocol fixes above (for an invariant the value is the worst violation observed, and the expected value is 0).\n\n"
)
#: What FI tells a call of a check's case it reads from what the call returns: the environment variable FI sets beside
#: ``FI_CELL_KIND=check`` (:func:`core.trial_runner.measure_oracles`), a JSON list of the names the plan's checks on that case
#: take from the call (each check's ``measure``, :func:`core.oracle_forms.read_names`). FI's own record of what it reads, so
#: the code never works out from the values which check it is answering; a call not told (unset) computes everything.
CHECK_READS_ENV = "FI_CHECK_READS"

#: The contract's one sentence about :data:`CHECK_READS_ENV`, said the same way in every request that describes a check's call.
CHECK_READS_RULE = (
    "For a `check` call FI also sets the environment variable `FI_CHECK_READS` to a JSON list of what the plan's checks "
    "read from what that call returns: each check's `measure` as written, then the names it uses. Compute every name in "
    "that list that the function returns, with the real simulation, by the same code any other call uses for it (an entry "
    "that is not one of its names, such as a formula, asks for nothing more); any other number may be skipped in that call "
    "(left out, or null with the reason under `why_missing`), so a check costs only what its own numbers cost. When the "
    "variable is not set, compute everything. When a check's `case` gives a setting that the study varies between its runs "
    "a list of its values, or \"every\", FI makes one call for each value, and each call's cell holds one of them. When its "
    "`case` names one of the model's equations by the equation's id (`\"E2\"`), the cell also holds inputs for that equation, "
    "each under the name of its function's parameter: read them from the cell and compute the equation at them."
)

#: How the simulation is checked when it is a function FI calls itself (the two-script layout). There is no FI_ORACLE
#: run and no ORACLE_JSON line there; saying otherwise sent repairs (and people) to write a branch nothing reads.
_TRIAL_CONTRACT = (
    "The contract: FI checks the simulation itself. For an oracle that names a `case` and a `measure`, FI calls the "
    "simulation function (run_trial or run_cell in simulate.py) on that case and computes the `measure` (one returned "
    "name, or a formula of them) from the dict it returns, so that function must return every name the measure uses, "
    "computed by the real simulation. If simulate.py defines both, FI calls run_trial (ONE trial) for a check of kind "
    "invariant and for every other check too, unless run_cell is built from calls to run_trial (a mean or rate over the study's "
    "own trials), when it calls run_cell; run_trial must "
    "stay ONE trial and never return or call run_cell. An oracle without a `case` is read from `def oracle() -> dict` in simulate.py, "
    "which computes each such check with the same simulation code and returns its value keyed by the check's name. "
    "FI sets the environment variable `FI_CELL_KIND` to `check` for that call (the case is the call's cell, with no "
    "extra key), and code that treats a search design or a grid row differently must take the `check` branch, as it "
    "does when the variable is unset. " + CHECK_READS_RULE + " "
    "There is no FI_ORACLE variable and no ORACLE_JSON line. Nothing the script writes decides pass or fail: the "
    "engine judges each value against the `expected` and `tolerance` the protocol fixes above (for an invariant the "
    "value is the worst violation observed, and the expected value is 0).\n\n"
)


_FRAME_CONTRACT = (
    "The contract: FI checks the simulation itself. For an oracle that names a `case` and a `measure`, FI calls the function "
    "`trial` in simulate.py on that case and computes the `measure` (one returned name, or a formula of them) from the "
    "result, so `trial` must return every name the measure uses, computed by the real simulation. An oracle without a `case` "
    "is read from `def oracle() -> dict` in simulate.py, which computes each such check with the same simulation code and "
    "returns its value keyed by the check's name. FI sets the environment variable `FI_CELL_KIND` to `check` for that call "
    "(the case is the call's cell, with no extra key), and code that treats a search design or a grid row differently must "
    "take the `check` branch, as it does when the variable is unset. " + CHECK_READS_RULE + " "
    "Nothing the script writes decides pass or fail: the engine judges each value against the `expected` and `tolerance` the "
    "protocol fixes above (for an invariant the value is the worst violation observed, and the expected value is 0).\n\n"
)


def directive(oracles: list[dict[str, Any]], found: list[str], disputed: list[str] | None = None, *,
              trial: bool = False, frame: bool = False) -> str:
    """What stands where a traceback would in the repair request. ``disputed``: the checks an earlier repair called wrong
    (their proposals wait for a person); they are left out of what to fix, and the script is not to be changed for them.
    ``trial``: the simulation is a function FI calls itself (the two-script layout), so the request states that
    contract and never the FI_ORACLE / ORACLE_JSON one, which does not exist there."""
    # The formula that computes a check's expected value is the plan's working for it, not something to write code toward.
    declared_block = json.dumps([{k: v for k, v in o.items() if k != "expected_formula"} if isinstance(o, dict) else o
                                 for o in oracles], indent=2)
    set_aside = (
        "Checks already found to be wrong themselves (by an earlier repair, or by FI's own look at them): " + ", ".join(repr(str(n)) for n in disputed) + ". "
        "What was found is recorded and waits for a person. Do not change the script for these checks (do not "
        "change how their values are computed to reach the declared expected value, skip them or hard-code their "
        "values): they go on failing until a person decides. If one of them is listed below as not checked or not a "
        "number, restore its honest measurement, nothing more. Fix only what is listed below.\n\n"
    ) if disputed else ""
    opening = (
        "This simulation has NOT run its experiment yet: FI first checked its oracles by calling the simulation function "
        "on each oracle's case (or `oracle()` for an oracle without a case), and that check did not pass. The account of "
        "a crash above does not apply.\n\n"
    ) if trial else (
        "This script has NOT run its experiment yet: it was run with the environment variable FI_ORACLE=1 to check its "
        "oracles, and that check did not pass. The account of a crash above does not apply.\n\n"
    )
    return (
        opening +
        "The oracles the design declares (independent of the script's own numbers):\n" + declared_block + "\n\n"
        + set_aside +
        "What went wrong:\n" + "\n".join(f"- {p}" for p in found) + "\n\n"
        + (_FRAME_CONTRACT if trial and frame else _TRIAL_CONTRACT if trial else _SCRIPT_CONTRACT) +
        "If a value is outside its tolerance, find out which is wrong before changing anything: the simulator or estimator (fix "
        "it) or the way the value is measured (fix that), and say which in `patch_summary`. Never make a check pass by "
        "measuring something else, skipping it or hard-coding its value: a check the script can always pass is not an oracle. If "
        "the checks were missing, add them for every declared oracle.\n\n"
        "The check itself can be what is wrong: an `expected` or `tolerance` the method cannot reach on that case (below its "
        "known error at that step or sample size), or a measurement that is not well defined (a convergence order read far "
        "from the asymptotic regime, two methods compared on different quantities), or an `expected` value that is simply "
        "miscalculated. You cannot change the protocol, and you must not bend the script to hide it: if the declared "
        "expected value is wrong and the script measures the right one, do NOT change the code to match it. Instead return "
        "`oracle_change`: a list of {\"name\": <the declared "
        "name>, \"expected\": <number>, \"tolerance\": <number>, \"tolerance_mode\": \"absolute\" | \"relative\", \"check\": "
        "<the corrected check, only if the measurement itself must change>, \"reason\": <the method's known error or the flaw, "
        "with the numbers>, \"disputed_step\": <the step of the check's reference or working that is wrong, quoted>, "
        "\"expected_formula\": <" + _EXPECTED_FORMULA_SHORT + ">}, and leave `code` empty: the script is kept as it is. "
        "When the check's expected value is the plan's own working (a derivation or its `expected_formula`), give "
        "`disputed_step` and `expected_formula` too: FI computes your formula itself, and the plan's model is asked to "
        "answer your objection. Code returned together with an "
        "`oracle_change` for a check not already listed as disputed is not used (it cannot be told apart from code bent to "
        "that check); when other problems need a fix too, you are asked for it again without the disputed check. A person "
        "decides whether to accept the change; nothing changes without them.\n\n"
        + ("Keep everything else unchanged: the same functions and the values they return, and every comment that marks "
           "where an equation of the plan's model is computed (`# E1`). When you fix the simulation, give each function you "
           "change whole (`trial` and its helpers; the frame is FI's); always give one sentence in `patch_summary`, and "
           "leave `give_up_reason` empty."
           if trial and frame else
           "Keep everything else unchanged: the same functions and the values they return, and every comment that marks "
           "where an equation of the plan's model is computed (`# E1`). When you fix the simulation, return the whole of "
           "simulate.py in `code`; always give one sentence in `patch_summary`, and leave `give_up_reason` empty."
           if trial else
           "Keep everything else unchanged: the same functions, outputs and figures, the handling of FI_PILOT and "
           "FI_REPLICATE_SEED, and the same final RESULT_JSON line. When you fix the script, return the whole script in "
           "`code`; always give one sentence in `patch_summary`, and leave `give_up_reason` empty.")
    )


#: How a repair writes the expected value it proposes as a formula, in the prompt (the full rule:
#: ``core.oracle_forms.EXPECTED_FORMULA_LANGUAGE``).
_EXPECTED_FORMULA_SHORT = ("the expected value as one formula FI can compute: numbers, + - * / **, pi, sqrt, exp, log, cos, "
                           "sin and the other usual functions, and the settings of the check's `case` by name")


#: The longest ``expected_formula`` a repair may propose (one formula, not a program).
def proposals(raw: Any, oracles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The usable entries of a repair's ``oracle_change``: each names a declared oracle, gives a finite ``expected`` and a
    non-negative ``tolerance``, and says why. Anything else is dropped, never guessed at."""
    names = {str(o.get("name")).strip().lower(): str(o.get("name")).strip() for o in oracles}
    out: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        name = names.get(str(item.get("name") or "").strip().lower())
        expected, tolerance = _num(item.get("expected")), _num(item.get("tolerance"))
        reason = str(item.get("reason") or "").strip()
        if name is None or expected is None or tolerance is None or tolerance < 0 or not reason:
            continue
        mode = "relative" if str(item.get("tolerance_mode") or "").strip().lower() == "relative" else "absolute"
        entry: dict[str, Any] = {"name": name, "expected": expected, "tolerance": tolerance, "tolerance_mode": mode, "reason": reason[:600]}
        step = " ".join(str(item.get("disputed_step") or "").split())
        if step:  # the code's question to the plan (core/oracle_challenge.py): words, so a cut loses only the end
            entry["disputed_step"] = step[:600]
        formula = " ".join(str(item.get("expected_formula") or "").split())
        if formula:
            # A formula is kept whole or not at all: cut at 600 characters it was a different expression, which then
            # failed to compute and was dropped with no word to the reader of the log.
            why = _forms.formula_problem(formula)  # the evaluator's own test, every limit of it
            if not why:
                entry["expected_formula"] = formula
            else:
                entry["expected_formula_dropped"] = (f"its `expected_formula` ({len(formula)} characters) cannot be "
                                                     f"computed: {why}")
        check = str(item.get("check") or "").strip()
        if check:
            entry["check"] = check[:600]
        out.append(entry)
    return out


def proposal_request(proposal: dict[str, Any]) -> str:
    """The ``--revise-plan`` request that applies one proposal to the plan, word for word.

    It is shown inside a double-quoted command a person copies into a shell, and the check and the reason are the model's
    own words: a quote, ``$``, a backtick or a backslash in them could end the argument or run something when pasted
    (``$(...)`` in bash, a backtick escape in PowerShell). Those become plain characters, so the pasted command only
    ever carries text."""
    change = f"expected {_fmt(proposal['expected'])}, tolerance {_fmt(proposal['tolerance'])} ({proposal['tolerance_mode']})"
    if proposal.get("check"):
        change += f", and its check reads: {proposal['check']}"
    return _shell_safe(f"Change the oracle '{proposal['name']}' to {change}. Reason: {proposal['reason']} Change nothing else.")


def _shell_safe(text: str) -> str:
    """``text`` with nothing a shell acts on inside double quotes: ``"`` and the curly double quotes PowerShell also
    ends a string on become ``'``, ``!`` (bash history) becomes ``.``, ``$``, backticks and backslashes are dropped, and
    line breaks become spaces."""
    text = re.sub(r'["“”„‟]', "'", text).replace("!", ".")
    # cmd.exe expands %NAME% even inside double quotes.
    text = re.sub(r"\s*%", " percent", text)
    text = re.sub(r"[$`\\]", "", text)
    return re.sub(r"\s+", " ", text).strip()
