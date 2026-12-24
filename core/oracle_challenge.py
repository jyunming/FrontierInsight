"""When the simulation and the plan's own working disagree, each side questions the other, and a third model judges.

A check against a known answer whose expected value FI computed itself from the plan's ``expected_formula``
(:func:`core.oracle_triage.formula_value`) is still only the plan's working: a plan once squared the real part of a
complex field instead of its modulus, and FI then refused the simulation's correct value twice and marked correct code
as failing. So a repair may question such a check, and the plan must answer:

1. **the code questions the plan** -- the repair names the step of the plan's working it disputes and gives the expected
   value as a formula FI can compute (:func:`challenge_of`). A challenge whose formula FI cannot compute, or that does
   not give the value the repair claims, is not taken (a number alone cannot be told apart from the measurement);
2. **the plan answers** -- the plan's model is shown the check and the objection, never the measured value, and either
   concedes with a corrected formula or stands and names what is wrong in the code (:func:`plan_prompt`);
3. **a third model judges** when the plan stands -- shown the check, both workings and the plan's answer, never the
   measured value (:func:`judge_prompt`).

FI computes every formula itself; a side's word alone settles nothing (:func:`settle`). The outcome is ``corrected``
(the plan conceded, or the judge sided with the code, with a formula FI computes to the challenge's value within the
check's own tolerance), ``code`` (the plan, or the judge, names a fault in the code: one more repair, told why), or
``unsettled`` (the check is set aside and goes on unconfirmed, with every side's reason). A corrected check is still the
plan's own working: it never counts as validation against a published value (:mod:`core.evidence`).
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

from . import oracle_check as _oracle
from . import oracle_forms as _forms

#: The prompts' nodes: the plan's model answers the objection (``plan_revise`` picks it, as for every plan change), and
#: the judge is the model named for ``oracle_review`` (a dot name falls back to its first part), else the main model.
PLAN_NODE = "plan_revise"
JUDGE_NODE = "oracle_review.judge"
#: Where FI keeps each answer (in ``.fi/oracle_triage.json``), so a resume never asks again.
RECORD_KEY = "challenge"


#: How close (relative) a number written in a formula or a text may come to the measured value before FI reads it as the
#: measurement itself: three significant digits.
_MEASURED_REL = 5e-3
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _near_measured(x: float, measured: float | None) -> bool:
    return (measured is not None and x == x and abs(x - measured) <= _MEASURED_REL * max(abs(measured), 1e-12)
            and not (x == 0 and measured != 0))


def without_measured(text: Any, measured: float | None) -> str:
    """``text`` with every number in it that is the measured value (to three significant digits) taken out: a blind
    model is shown the code's words, never what the simulation measured (FI knows that value, so this is exact)."""
    text = " ".join(str(text or "").split())
    if measured is None:
        return text

    def one(m: re.Match[str]) -> str:
        try:
            return "(a value not shown)" if _near_measured(float(m.group(0)), measured) else m.group(0)
        except ValueError:
            return m.group(0)

    return _NUMBER_RE.sub(one, text)


def without_numbers(text: Any) -> str:
    """``text`` with every number in it taken out. The step a repair disputes is written by a model that saw what the
    simulation measured, and it may write that value at any rounding, so no number of its own reaches a blind model:
    the argument stays in its words, and the value it claims is carried by its formula, which FI computes. A digit that is
    part of a name (``rk4``, ``N80``, ``x_0``) is the name's and is kept; a value spelled in words is not recognised."""
    return _NUMBER_RE.sub("(a value not shown)", " ".join(str(text or "").split()))


def _same_formula(a: Any, b: Any) -> bool:
    return bool(a) and "".join(str(a).split()).lower() == "".join(str(b or "").split()).lower()


def computes(oracle: dict[str, Any], formula: Any, measured: float | None = None,
             constants: dict[str, float] | None = None) -> float | None:
    """What ``formula`` gives on the check's own case, computed by FI, or ``None`` when FI cannot read it surely (a
    number restated, a name nothing sets, more than one reading). With ``measured`` (a formula written by a side that
    saw the measurement): a formula whose value does not depend on the check's case is the measurement restated, not a
    working (:func:`_depends_on_case`). ``constants``: the plan's own stated values by name
    (:func:`core.oracle_forms.fixed_settings`), which a working may name (``length / speed``) or write as the very
    number the plan states."""
    from . import oracle_triage as _triage

    if not isinstance(formula, str) or not formula.strip():
        return None
    probe = {**oracle, "expected_formula": formula}
    try:
        value, _why, unset, used = _forms._formula_result(probe, _numbers(constants))
    except Exception:  # noqa: BLE001 -- a formula FI cannot compute decides nothing
        return None
    if value is None or unset or _triage.num(value) is None:
        return None
    text = used or formula
    if _triage.ambiguous(text) or _triage._degrees_unconverted(text):
        return None
    tree, _ = _forms._tree(text, {**_forms.FUNCTIONS, **_forms.SPECIAL_FUNCTIONS})
    if tree is None or not any(isinstance(n, (ast.BinOp, ast.Call, ast.Name)) for n in ast.walk(tree)):
        return None  # a number restated is not a working
    if measured is not None and not _depends_on_case(oracle, formula, float(value), constants):
        return None  # the same number whatever the case: the measurement written as a formula, not a working
    return float(value)


def _moved(values: dict[str, Any]) -> dict[str, Any]:
    """Each number of ``values`` moved by a factor of its own (1.1, 1.3, 1.7, ... in name order; 0 becomes 0.1): moved
    all by one factor, a ratio of settings (``a / b``) would not move and would read as a number restated."""
    factors = (1.1, 1.3, 1.7, 2.3, 2.9, 3.7, 4.3, 5.3, 6.1, 7.1)
    out = dict(values)
    numbers = sorted(k for k, v in values.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
    for i, k in enumerate(numbers):
        f = factors[i % len(factors)] + 0.01 * (i // len(factors))
        out[k] = values[k] * f if values[k] else 0.1 * f
    return out


def _numbers(values: dict[str, Any] | None) -> dict[str, float]:
    """The plan's stated values that a working may use: finite numbers whose name is not one the calculator already
    reads (a plan value named ``pi`` is the calculator's pi, not a setting a working is built from)."""
    taken = {*_forms.FUNCTIONS, *_forms.CONSTANTS, *_forms.SPECIAL_FUNCTIONS, *_forms.PROSE_FUNCTIONS}
    return {str(k): float(v) for k, v in (values or {}).items()
            if str(k) not in taken and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


def _nudged(values: dict[str, float]) -> dict[str, float]:
    """Each stated value moved by a small factor of its own (1%, 2%, ... in name order): enough for a working from them
    to give another value, a ratio of two included, and small enough to keep a square root or a logarithm of them
    defined."""
    return {k: (v * (1.0 + 0.01 * (i + 1)) if v else 0.01 * (i + 1)) for i, (k, v) in enumerate(sorted(values.items()))}


def _depends_on_case(oracle: dict[str, Any], formula: str, value: float,
                     constants: dict[str, float] | None = None) -> bool:
    """Whether ``formula`` gives another value when every number of the check's case, and every stated value of the plan
    (``constants``, by name), is moved by a factor of its own: a working from them does, a number restated in any form
    (``0.5 * 1``, ``n*0 + 1/2``) does not. A stated value is the plan's where the working names it (``length /
    speed``) or writes the very number FI holds for it (``500/1.2`` for a length of 500 over a speed of 1.2):
    moved with it. A number that only rounds to a stated value (``499`` for 500) is not that value, and a small whole
    number is never taken for one (the 2 of ``2*pi``); a working names such a value."""
    case = oracle.get("case") if isinstance(oracle.get("case"), dict) else {}
    moved = _moved(case)
    stated = _numbers(constants)
    if stated:
        for moved_stated in (_nudged(stated), _moved(stated)):  # a small move, then a large one (a step, a floor)
            shifted = _NUMBER_RE.sub(lambda m: _shift_stated(m.group(0), stated, moved_stated), formula)
            try:
                again, _w, _u, _used = _forms._formula_result({**oracle, "expected_formula": shifted}, moved_stated)
            except Exception:  # noqa: BLE001 -- not computable moved: judged on the case below
                again = None
            if again is not None and abs(float(again) - value) > 1e-9 * max(abs(value), 1e-12):
                return True
    if moved == case:
        return False
    try:
        again, _why, _unset, _used = _forms._formula_result({**oracle, "case": moved, "expected_formula": formula},
                                                            stated or None)
    except Exception:  # noqa: BLE001 -- a formula that cannot be computed at the moved case does change with it
        return True
    if again is None:
        return True
    return abs(float(again) - value) > 1e-9 * max(abs(value), 1e-12)


def _small_whole(number: float) -> bool:
    return number.is_integer() and abs(number) <= 10


def _shift_stated(text: str, stated: dict[str, float], moved: dict[str, float]) -> str:
    """``text`` (one number of a formula) as the moved value of the plan's stated value it is exactly (the number FI
    holds for it, :func:`_depends_on_case`), else as written. A small whole number is never taken for a stated value
    (a 2 in ``2*pi`` is not a setting); a working names such a value."""
    try:
        number = float(text)
    except ValueError:
        return text
    if _small_whole(number):
        return text
    for name, value in stated.items():
        if number == value:
            return repr(moved[name])
    return text


def _within(oracle: dict[str, Any], a: float | None, b: float | None) -> bool:
    """Whether two values lie within the check's own tolerance of each other (never widened), whichever is named first.
    A relative tolerance is taken at each value and the smaller limit used (two values far from the plan's are compared
    at their own size); any other is the limit the check is judged by (an absolute tolerance as written, a tolerance of
    0 as rounding at the check's own scale, so floating-point noise around 0 is not a difference)."""
    if a is None or b is None:
        return False
    if a == b:
        return True  # equal values agree at any tolerance (a relative one has no limit at 0)
    _expected, limit, mode = _oracle.limit_of(oracle)
    tolerance = _triage_num(oracle.get("tolerance"))
    if mode == "relative" and tolerance is not None and tolerance > 0:
        limits = [_oracle.limit_of({**oracle, "expected": v})[1] for v in (a, b)]
        return None not in limits and abs(a - b) <= min(limits)
    return limit is not None and abs(a - b) <= limit


def zero_by_form(oracle: dict[str, Any]) -> bool:
    """Whether the check measures how far a rule of mathematics is broken (a conserved quantity, a symmetry) and expects
    0, which is 0 by its form: its expected value is never disputed or corrected to a measured size. A second
    implementation is not such a check: its 0 says that two computations give the same number, which holds only when
    they compute the same quantity (not a limit against a finite run, nor two estimators of different things), so it is
    the plan's claim like any expected value the plan writes, and FI's referee may find it wrong
    (:data:`core.oracle_forms.RULE_KINDS`)."""
    return _oracle.kind_of(oracle) in _forms.RULE_KINDS and _oracle.limit_of(oracle)[0] == 0


def challenge_of(oracle: dict[str, Any], proposal: dict[str, Any], measured: float | None = None,
                 constants: dict[str, float] | None = None) -> tuple[dict[str, Any] | None, str]:
    """The repair's question to the plan, as FI takes it: ``({step, formula, value, reason, measured}, "")``, or
    ``(None, why)`` when it cannot be taken (no step named, no formula FI computes, a formula that restates the measured
    value, or one that does not give the value claimed). ``measured``: what the simulation measured on the check's case;
    kept with the challenge for FI's own use; the step a blind model is shown carries no number at all
    (:func:`without_numbers`)."""
    if zero_by_form(oracle):
        return None, ("the check measures how far a rule is broken, which is 0 by its form: its expected value is not "
                      "disputed, the code is what a repair changes")
    step = without_numbers(proposal.get("disputed_step"))[:600]
    formula = str(proposal.get("expected_formula") or "").strip()
    if not step or not formula:
        return None, ("it does not name the step of the plan's working it disputes and give the expected value as a "
                      "formula (`disputed_step`, `expected_formula`)")
    value = computes(oracle, formula, measured, constants)
    if value is None:
        return None, (f"FI cannot compute its formula ({formula[:120]}) on the check's case as a working: it must use the "
                      "case's settings or the plan's stated values (by name, or as the number the plan states) and may "
                      "not write the measured value as a number")
    claimed = proposal.get("expected")
    if isinstance(claimed, (int, float)) and not isinstance(claimed, bool) and not _within(oracle, value, float(claimed)):
        return None, (f"its formula gives {_oracle.fmt_digits(value)}, not the {_oracle.fmt_digits(claimed)} it claims")
    return {"step": step, "formula": formula, "value": value, "measured": measured,
            "reason": " ".join(str(proposal.get("reason") or "").split())[:600]}, ""


def _check_lines(oracle: dict[str, Any]) -> str:
    """The check as both the plan and the judge see it: its statement, case, measure, reference and the plan's formula.
    Never the measured value."""
    case = oracle.get("case")
    return "\n".join([
        f"- Name: `{str(oracle.get('name') or '').strip()}`",
        f"- Kind: {_oracle.kind_of(oracle) or _oracle.kind_written(oracle) or '(not given)'}",
        f"- What it checks: {' '.join(str(oracle.get('check') or '').split())[:1200] or '(not given)'}",
        f"- The case it runs on: {json.dumps(case, default=str) if isinstance(case, dict) and case else '(not given)'}",
        f"- How its number is computed from what the simulation returns: `{str(oracle.get('measure') or '').strip()}`",
        f"- The plan's working (its reference): {' '.join(str(_oracle.reference_of(oracle) or '').split())[:2000]}",
        f"- The plan's expected value as a formula: `{str(oracle.get('expected_formula') or '').strip()}`",
    ])


def plan_prompt(template: Any, *, topic: str, oracle: dict[str, Any], challenge: dict[str, Any]) -> str:
    """The plan's model asked to answer the code's objection (prompt ``oracle_challenge_plan``)."""
    return template.substitute(
        topic=" ".join(str(topic or "").split())[:1500], check=_check_lines(oracle),
        step=challenge["step"], formula=challenge["formula"], language=_forms.EXPECTED_FORMULA_LANGUAGE)


def judge_prompt(template: Any, *, topic: str, oracle: dict[str, Any], challenge: dict[str, Any],
                 answer: dict[str, Any]) -> str:
    """The judge asked to decide between the plan's working and the code's objection (prompt ``oracle_challenge_judge``)."""
    return template.substitute(
        topic=" ".join(str(topic or "").split())[:1500], check=_check_lines(oracle),
        step=challenge["step"], formula=challenge["formula"],
        plan_answer=str(answer.get("why") or "(no reason given)")[:1500],
        plan_fault=str(answer.get("code_fault") or "(none named)")[:800],
        language=_forms.EXPECTED_FORMULA_LANGUAGE)


def parse_plan(parsed: Any) -> dict[str, Any]:
    """The plan's answer: ``{"answer": "concede" | "stand", "formula", "code_fault", "why"}``. A reply that is not one
    JSON object, or names neither, stands (the plan's working is kept as it was; only the judge is then asked)."""
    if not isinstance(parsed, dict):
        return {"answer": "stand", "formula": "", "code_fault": "", "why": "the plan's model gave no usable answer"}
    answer = str(parsed.get("answer") or "").strip().lower()
    return {"answer": "concede" if answer.startswith("concede") else "stand",
            "formula": str(parsed.get("expected_formula") or "").strip(),
            "code_fault": " ".join(str(parsed.get("code_fault") or "").split())[:800],
            "why": " ".join(str(parsed.get("why") or "").split())[:1500]}


def parse_judge(parsed: Any) -> dict[str, Any]:
    """The judge's verdict: ``{"side": "plan" | "code" | "undecided", "formula", "why"}`` (anything else is undecided)."""
    if not isinstance(parsed, dict):
        return {"side": "undecided", "formula": "", "why": "the judge gave no usable answer"}
    side = str(parsed.get("side") or "").strip().lower()
    return {"side": side if side in ("plan", "code") else "undecided",
            "formula": str(parsed.get("expected_formula") or "").strip(),
            "why": " ".join(str(parsed.get("why") or "").split())[:1500]}


def settle(oracle: dict[str, Any], challenge: dict[str, Any], answer: dict[str, Any],
           verdict: dict[str, Any] | None) -> dict[str, Any]:
    """What the exchange decides, FI computing every formula itself: ``{"outcome", "expected"?, "by", "text"}``.

    - ``corrected``: the plan conceded, or the judge sided with the code, AND that side's formula gives the challenge's
      value within the check's own tolerance: the check's expected value becomes that value;
    - ``code``: the plan stood and named a fault in the code, and the judge sided with the plan with a formula FI
      computes to the plan's value: the code is repaired once more, told why;
    - ``unsettled``: anything else, including a judge whose own working gives a third value (the plan and the code may
      both be wrong); the check is set aside and goes on unconfirmed, with every side's reason."""
    name = str(oracle.get("name") or "").strip()
    target = challenge["value"]
    plan_value = computes(oracle, answer.get("formula")) if answer.get("answer") == "concede" else None
    echoed = []
    if answer.get("answer") == "concede" and _same_formula(answer.get("formula"), challenge["formula"]):
        echoed.append("the plan's model conceded with the code's own formula, copied")
        plan_value = None
    if answer.get("answer") == "concede" and _within(oracle, plan_value, target):
        return {"outcome": "corrected", "expected": target, "by": "the plan's model conceded",
                "text": (f"the plan's model, asked about the step '{challenge['step'][:160]}' and never shown the "
                         f"measured value, corrected its working to {_oracle.fmt_digits(plan_value)}")}
    judged = verdict or {}
    side = judged.get("side")
    judge_value = computes(oracle, judged.get("formula"))
    copied = side == "code" and _same_formula(judged.get("formula"), challenge["formula"])
    if copied:
        echoed.append("the judge sided with the code with the code's own formula, copied")
    if side == "code" and not copied and _within(oracle, judge_value, target):
        return {"outcome": "corrected", "expected": target, "by": "the judge",
                "text": (f"a third model, never shown the measured value, sided with the code: "
                         f"{str(judged.get('why') or '')[:300]} (its formula gives {_oracle.fmt_digits(judge_value)})")}
    plan_now = computes(oracle, oracle.get("expected_formula"))
    if side == "plan" and answer.get("answer") == "stand" and answer.get("code_fault") and _within(oracle, judge_value,
                                                                                                    plan_now):
        return {"outcome": "code", "by": "the judge",
                "text": (f"the plan's model stands by its working and names a fault in the code "
                         f"({answer['code_fault'][:300]}); a third model sided with the plan: "
                         f"{str(judged.get('why') or '')[:300]}")}
    reasons = [f"the code: {challenge.get('reason') or challenge['step']}"[:400],
               f"the plan: {answer.get('why') or answer.get('code_fault') or 'no reason given'}"[:400], *echoed]
    if verdict is not None:
        reasons.append(f"the judge ({side}): {verdict.get('why') or 'no reason given'}"[:400])
        if judge_value is not None and not _within(oracle, judge_value, target) and not _within(oracle, judge_value,
                                                                                               plan_now):
            # A third value: the plan's working and the code may both be wrong.
            reasons.append(f"the judge's own working gives {_oracle.fmt_digits(judge_value)}, neither the code's "
                           f"{_oracle.fmt_digits(target)} nor the plan's "
                           f"{_oracle.fmt_digits(plan_now) if plan_now is not None else 'value'}: the plan's working and "
                           "the code may both be wrong")
    return {"outcome": "unsettled", "by": "", "text": (
        f"the simulation and the plan's own working disagree on the check '{name}' and neither is confirmed: "
        + "; ".join(reasons))}


# --- the last referee: the value computed numerically from the definitions, not from anyone's working ------------------

#: The node of the request for the numerical computation: the model named for ``oracle_review`` answers it.
NUMERIC_NODE = "oracle_review.numeric"
#: The line the numerical script prints last.
NUMERIC_LINE = "NUMERIC_JSON:"
#: How long FI lets the numerical script run.
NUMERIC_TIMEOUT_S = 300


def numeric_timeout(run_limit_s: float | None) -> int:
    """How long FI lets the numerical computation of one known answer run: never longer than a run of the study is allowed
    (``execution.timeout_s``; a check of one number must not outlast the study it checks) and at most
    ``NUMERIC_TIMEOUT_S``."""
    try:
        limit = float(run_limit_s) if run_limit_s else NUMERIC_TIMEOUT_S
    except (TypeError, ValueError):
        limit = NUMERIC_TIMEOUT_S
    return int(max(1, min(NUMERIC_TIMEOUT_S, limit)))
# What a numerical script may not do: use the simulation's own code (it would agree with the code by construction).
_FORBIDDEN = ("import simulate", "from simulate", "from code", "import code", "sys.path", "importlib", "__import__",
              "open(", "subprocess", "os.system", "os.popen", "pathlib", "read_text", "read_bytes", "glob", "listdir",
              "os.walk", "scandir", "shutil", "ctypes", "exec(", "eval(")


def _model_lines(protocol: dict[str, Any] | None) -> str:
    """The model behind the numbers, as its equations' definitions only: never a check's working or expected value."""
    view = _oracle.model_view((protocol or {}).get("model")) if isinstance(protocol, dict) else None
    if not view:
        return "(the plan gives no model)"
    rows = [f"- {view['summary']}"] if view.get("summary") else []
    for eq in view.get("equations") or []:
        if isinstance(eq, dict):
            text = " ".join(str(eq.get("formula") or eq.get("equation") or eq.get("text") or "").split())
            if text:
                rows.append(f"- {str(eq.get('id') or '').strip()}: {text}"[:600])
    return "\n".join(rows)[:5000] or "(the plan gives no model)"


def _fixed_values(oracle: dict[str, Any], protocol: dict[str, Any] | None) -> str:
    """The plan's own fixed values (``constants``), one a line: a number, a word, yes or no, or a list of them. One that equals the
    check's expected value is named without its value, so a script that needs it says so instead of taking it from memory. A
    script that was not told them took a value from memory, slightly another one, and its number then agreed with neither side."""
    constants = (protocol or {}).get("constants") if isinstance(protocol, dict) else None
    answers = [a for a in (_triage_num(oracle.get("expected")), _triage_num(_plan_formula_value(oracle, protocol))) if a is not None]
    rows = []
    for name, value in (constants.items() if isinstance(constants, dict) else ()):
        each = list(value) if isinstance(value, (list, tuple)) else [value]
        if not each or not all(isinstance(v, (int, float, str)) for v in each):
            continue
        numbers = [_triage_num(v) for v in each if not isinstance(v, bool)]
        if any(n is not None and math.isclose(n, a, rel_tol=1e-6) for n in numbers for a in answers):
            rows.append(f"- {name}: fixed by the study, its value not shown here; a script that needs it raises an error that names it")
        else:
            rows.append(f"- {name} = {value}"[:200])
    return "\n".join(rows)[:3000] or "(the plan states none)"


def numeric_prompt(template: Any, *, topic: str, oracle: dict[str, Any], protocol: dict[str, Any] | None) -> str:
    """The request for a small script that computes the check's number on its case numerically from the definitions
    (prompt ``oracle_numeric_reference``). Shown: the topic, the model's equations, the plan's fixed values, the check's
    statement, case and measure. Never shown: the check's reference or working, its expected value, either side's value, the measurement."""
    case = oracle.get("case")
    return template.substitute(
        topic=" ".join(str(topic or "").split())[:1500], model=_model_lines(protocol), fixed=_fixed_values(oracle, protocol),
        name=str(oracle.get("name") or "").strip(),
        check=without_measured(without_measured(oracle.get("check"), _triage_num(oracle.get("expected"))),
                               _triage_num(_plan_formula_value(oracle, protocol)))[:1200] or "(not given)",
        case=json.dumps(case, default=str) if isinstance(case, dict) and case else "(not given)",
        measure=str(oracle.get("measure") or "").strip() or "(not given)", line=NUMERIC_LINE)


def script_block(reply: Any) -> str:
    """The reply's first fenced Python block, as written (``""`` when there is none), whether or not FI would run it."""
    import re

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", str(reply or ""), re.DOTALL)
    return (blocks[0] if blocks else "").strip()


def numeric_script(reply: Any) -> tuple[str, str]:
    """``(the script, "")`` from the reply's one fenced Python block, or ``("", why)`` when there is none or it uses the
    simulation's own code (or reads or runs anything else)."""
    import re

    script = script_block(reply)
    if not script:
        return "", "the reply held no Python script"
    bad = next((f for f in _FORBIDDEN if re.search(r"(?<![\w.])" + re.escape(f) + (r"(?!\w)" if f[-1].isalnum() else ""),
                                                   script)), None)
    if bad:
        return "", f"the script uses `{bad}`: it must compute the number from the definitions alone"
    return script + "\n", ""


#: How much of a failed script's error output its one fix is shown (the end of a traceback says where and why).
FIX_ERROR_LINES = 25
FIX_ERROR_CHARS = 3000


def failure_tail(stderr: str) -> str:
    """The end of a failed script's error output, as its one fix is shown it."""
    lines = [line.rstrip() for line in str(stderr or "").strip().splitlines()]
    return "\n".join(lines[-FIX_ERROR_LINES:])[-FIX_ERROR_CHARS:]


def numeric_fix_prompt(template: Any, *, request: str, script: str, error: str) -> str:
    """The one request to fix a numerical script that failed or that FI refused to run (prompt
    ``oracle_numeric_fix``): the model is shown its own script, what went wrong (the end of the traceback, or why FI
    refused it) and the request it answered (:func:`numeric_prompt`), which never holds either working, the check's
    expected value or the measurement; nothing else is added."""
    return template.substitute(script=str(script or "").strip()[:20000], error=str(error or "").strip()[:FIX_ERROR_CHARS],
                               request=str(request or ""))


def numeric_value(stdout: str) -> tuple[float | None, str, float | None]:
    """``(the value, how, its error)`` from the script's last ``NUMERIC_JSON:`` line, or ``(None, why, None)``. The
    error is the script's own numerical error bound as a number (finite, >= 0); absent (``None``) when not given."""
    from . import oracle_triage as _triage

    for line in reversed(str(stdout or "").splitlines()):
        if line.startswith(NUMERIC_LINE):
            try:
                data = json.loads(line[len(NUMERIC_LINE):])
            except ValueError:
                return None, "its last line could not be read", None
            value = _triage.num(data.get("value")) if isinstance(data, dict) else None
            how = " ".join(str((data or {}).get("how") or "").split())[:400] if isinstance(data, dict) else ""
            error = _triage.num(data.get("error")) if isinstance(data, dict) else None
            error = error if error is not None and error >= 0 else None
            return (value, how, error) if value is not None else (None, "it gave no finite value", None)
    return None, f"it printed no `{NUMERIC_LINE}` line", None


def settle_numeric(oracle: dict[str, Any], challenge: dict[str, Any], verdict: dict[str, Any] | None,
                   numeric: float | None, how: str, before: dict[str, Any]) -> dict[str, Any]:
    """The exchange decided by the number FI computed numerically (``before``: what :func:`settle` said without it).

    - it agrees with the code: ``corrected`` to the code's value;
    - it agrees with the plan's working: ``code`` (the code is repaired, told the value);
    - it agrees with the judge's third value: ``both`` -- the plan's working and the code were both wrong; the check is
      corrected to that value (two independent workings agree on it) and the code is repaired towards it;
    - anything else: ``unsettled``, as before, with the number said."""
    if numeric is None:
        return {**before, "text": before["text"] + f"; the numerical computation gave no value ({how})"}
    target = challenge["value"]
    plan_now = computes(oracle, oracle.get("expected_formula"))
    judge_formula = str((verdict or {}).get("formula") or "")
    judge_value = computes(oracle, judge_formula)
    said = f"an independent numerical computation from the definitions gives {_oracle.fmt_digits(numeric)} ({how})"
    if _within(oracle, numeric, target):
        return {"outcome": "corrected", "expected": target, "by": "a numerical computation",
                "text": f"{said}, as the code does: the plan's working was wrong"}
    if _within(oracle, numeric, plan_now):
        return {"outcome": "code", "by": "a numerical computation",
                "text": f"{said}, as the plan's working does: the code is wrong"}
    if _within(oracle, numeric, judge_value) and judge_value is not None:
        return {"outcome": "both", "expected": judge_value, "formula": judge_formula, "by": "a numerical computation",
                "text": (f"{said}, as the judge's working does, and neither the code's {_oracle.fmt_digits(target)} nor "
                         f"the plan's {_oracle.fmt_digits(plan_now) if plan_now is not None else 'value'}: the plan's "
                         "working and the code were both wrong")}
    return {**before, "text": before["text"] + f"; {said}, which agrees with none of them"}


# --- the referee FI asks itself: a check the plan worked out still fails after the repairs, and nothing objected ------

#: Where FI keeps each referee's number (in ``.fi/oracle_triage.json``), keyed by the check's version.
REFEREE_KEY = "referee"


def settle_referee(oracle: dict[str, Any], measured: float | None, plan_value: float | None, numeric: float | None,
                   how: str) -> dict[str, Any]:
    """A failing check whose expected value is the plan's (``plan_value``, :func:`referee_expected`), decided by the
    number computed numerically from the definitions (``numeric``), never shown the plan's value or the measurement:
    ``{"outcome", "expected"?, "by", "text"}``.

    - it agrees with the simulation and not with the plan: ``corrected`` to the numerical value (two workings
      independent of each other, the simulation and the script, agree on it; never to the measured value itself);
    - it agrees with the plan and not with the simulation: ``code`` (the code is repaired, told the value, when a repair
      is left);
    - it agrees with both, with neither, or gave no value: ``unsettled``, the number said."""
    name = str(oracle.get("name") or "").strip()
    if numeric is None:
        return {"outcome": "unsettled", "by": "", "text": (
            f"the check '{name}' still fails and the numerical computation from the definitions gave no value ({how})")}
    said = f"an independent numerical computation from the definitions gives {_oracle.fmt_digits(numeric)} ({how})"
    with_code, with_plan = _within(oracle, numeric, measured), _within(oracle, numeric, plan_value)
    if with_code and not with_plan and zero_by_form(oracle):
        return {"outcome": "unsettled", "by": "", "text": (
            f"the check '{name}' still fails and {said}, as the simulation does; the check measures how far a rule is "
            "broken, which is 0 by its form, so FI does not correct it to the measured size: it goes on unconfirmed")}
    if with_code and not with_plan:
        return {"outcome": "corrected", "expected": numeric, "by": "a numerical computation",
                "text": f"{said}, as the simulation does and not the plan's expected value "
                        f"{_oracle.fmt_digits(plan_value)}: the plan's value was wrong"}
    if with_plan and not with_code:
        return {"outcome": "code", "by": "a numerical computation",
                "text": f"{said}, as the plan's expected value does: the code is wrong"}
    return {"outcome": "unsettled", "by": "", "text": (
        f"the check '{name}' still fails and {said}, which "
        + ("agrees with both the simulation and the plan's expected value within the check's tolerance" if with_code
           else "agrees with neither the simulation nor the plan's expected value"))}


def separate_computation(oracle: dict[str, Any], measured: float | None, plan_value: float | None,
                         numeric: dict[str, Any] | None, *, independent: bool) -> dict[str, Any] | None:
    """What a failing check the study goes on with keeps of the number computed from the definitions (the referee's):
    ``{"value", "agrees_with": "simulation" | "plan" | "both" | "neither", "how", "same_model"}``, or ``None`` when it gave no
    number. It is said beside the check's failure, so a check whose own expected value is wrong is not read as a fault of
    the simulation, nor the other way round; it never makes the check pass. ``same_model``: the script was written by the
    model that wrote the simulation (never shown its code or its number)."""
    value = _triage_num((numeric or {}).get("value"))
    if value is None:
        return None
    with_code, with_plan = _within(oracle, value, measured), _within(oracle, value, plan_value)
    side = "both" if with_code and with_plan else "simulation" if with_code else "plan" if with_plan else "neither"
    return {"value": value, "agrees_with": side, "how": str((numeric or {}).get("how") or ""),
            "same_model": not independent, **({"by_form": True} if zero_by_form(oracle) else {})}


def referee_expected(oracle: dict[str, Any]) -> float | None:
    """The plan's expected value the referee judges a failing check against: the number the check uses, whether the
    plan worked it out or typed it (either is the plan model's claim, never ground truth). ``None`` for a published
    value (a measured fact is never corrected by a computation from the model's own definitions) and for a check FI
    cannot judge (no number or tolerance)."""
    if _oracle.kind_of(oracle) == "published_value":
        return None
    expected, limit, _mode = _oracle.limit_of(oracle)
    return expected if limit is not None and math.isfinite(expected) else None


def three_disagree(oracle: dict[str, Any], judged: dict[str, Any], referee: dict[str, Any] | None) -> dict[str, Any] | None:
    """A failing check whose three numbers disagree pairwise, each judged by its own error: the simulation's measured value
    (its trials' standard error, ``mc.se``), the plan's expected value (exact: a derivation has no error) and the referee's
    number (its own ``error``). Only a referee that sided with neither working by the check's tolerance (``unsettled``)
    counts, never on a violation kind that expects 0 (an invariant, a symmetry, a second implementation): a second
    implementation's 0 may be corrected towards a referee that sides with the simulation (:func:`zero_by_form`), but a
    referee that sides with neither is no ground to hand the study back; a number with no error given has an unknown
    error, and nothing is found. ``{"numbers", "gaps"}`` when every pair is more than ``mc_error.BAND_SE`` of its standard errors apart, else None;
    a pair whose errors are both 0 is apart only beyond the check's own tolerance (no difference is beyond a zero error)."""
    mc = judged.get("mc") if isinstance(judged.get("mc"), dict) else {}
    numeric = (referee or {}).get("numeric") if isinstance((referee or {}).get("numeric"), dict) else {}
    plan, sim, sim_err = referee_expected(oracle), _triage_num(judged.get("value")), _triage_num(mc.get("se"))
    ref, ref_err = _triage_num(numeric.get("value")), _triage_num(numeric.get("error"))
    violation_zero = _oracle.kind_of(oracle) in _forms.VIOLATION_KINDS and _oracle.limit_of(oracle)[0] == 0
    if (judged.get("passed_by_engine") is not False or (referee or {}).get("outcome") != "unsettled" or violation_zero
            or plan is None or sim is None or ref is None or sim_err is None or ref_err is None or min(sim_err, ref_err) < 0):
        return None
    from .mc_error import BAND_SE

    gaps: dict[str, dict[str, Any]] = {}
    for key, a, b, err in (("simulation_vs_plan", sim, plan, sim_err), ("reference_vs_plan", ref, plan, ref_err),
                           ("simulation_vs_reference", sim, ref, math.hypot(sim_err, ref_err))):
        if (_within(oracle, a, b) if err == 0 else abs(a - b) <= BAND_SE * err):
            return None
        gaps[key] = {"gap": abs(a - b), "standard_errors": abs(a - b) / err if err else None}
    return {"numbers": {"plan": plan, "simulation": {"value": sim, "error": sim_err},
                        "reference": {"value": ref, "error": ref_err,
                                      **{k: numeric[k] for k in ("how", "model", "script") if k in numeric}}},
            "gaps": gaps}


def _triage_num(value: Any) -> float | None:
    from . import oracle_triage as _triage

    return _triage.num(value)


def _plan_formula_value(oracle: dict[str, Any], protocol: dict[str, Any] | None) -> float | None:
    try:
        value, _why, unset, _used = _forms._formula_result(oracle, _forms.fixed_settings(protocol))
    except Exception:  # noqa: BLE001
        return None
    return None if unset else value
