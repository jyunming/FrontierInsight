"""A commissioned study's known values, each computed from its source before the plan, with the answer kept from the model.

Per value the model writes one program from the source's text (the value withheld); FI runs it apart from the quest and
judges what it printed (``.fi/known_values.json``). A value FI cannot confirm goes on, said to the plan; when a second,
independent program agrees with a first that missed the value, that is said too (``computed_other``, and a row of the
quality report), but the study is not handed back: FI's own programs are a model's derivation, which does not overrule
the source's value.
"""

from __future__ import annotations

import ast
import json
import math
import re
import secrets
import time
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from typing import Any, Awaitable, Callable

from . import commission as _commission
from .oracle_triage import num as _number

LINE = "KNOWN_JSON:"
ROUTES = ("formula", "definition")  # the two ways a program computes a value (agents/known_value_program.md)
RECORD = "known_values.json"  # in .fi/
WITHHELD = "[value withheld]"
EXCERPT_CHARS = 12000  # how much of the source text the program's writer is shown
_HEAD_CHARS = 2000  # ... of which the opening of the text, when the passage is further in
_BEFORE_CHARS = 2000  # ... and of the text before the passage: the rest is what follows it (its definitions)
# A display equation whose formula did not survive the conversion to text: a numbered row with nothing in it.
_LOST_EQUATION = re.compile(r"^\s*\|\s*\(\d+\)\s*\|\s*$", re.M)
_SECOND = ("Another program computed this value before yours, and FI is checking it: write yours on your own, from "
           "the definitions in the text, without guessing what the other found.")

Ask = Callable[..., Awaitable[str]]  # (prompt, second program[, deadline_s]) -> the reply
Execute = Callable[..., Awaitable[tuple[int, str, str]]]  # (the program[, limit_s]) -> (returncode, stdout, stderr)

# A commission's hours bound the check (core/engine_plan.py gives it SHARE of the study's time left, less what is kept
# for the analysis and the paper): measured on stored studies with a 1 h commission, the check took 1.3 to 5.1 minutes
# of a room of about 49 (9.2 in one with two slow programs), and one program that took a model 10 minutes to write made
# it 12.9. SHARE keeps all of them whole, that one too (about 14.7 minutes of that room): the bound is for a request
# that never ends, and checks are kept over minutes. Each request may take what is left of the budget, a run no more,
# and no program is asked for with under FLOOR_S left (twice the time nine requests in ten took). A value cut or not reached
# goes on unconfirmed, is said in the quality report, and is computed again by a later pass with the time.
SHARE = 0.30
FLOOR_S = 60.0
TIME_CUT = "not computed: the study's time was kept for its run"


def _decimal(value: float | Decimal) -> Decimal:  # a commission's value is a finite number (core/commission.py)
    return value if isinstance(value, Decimal) else Decimal(repr(float(value))).normalize()


def written(kv: dict[str, Any]) -> Decimal:
    """A known value as its passage writes it: 0.400 keeps the three digits that the number read from the file (0.4)
    lost; the number's own digits when the passage writes it with no more."""
    value = float(kv["value"])
    best = _decimal(value)
    for m in _commission._NUMBER.finditer(str(kv.get("passage") or "")):
        found = _commission.number_value(m)
        if found is None or not math.isclose(abs(found), abs(value), rel_tol=1e-9, abs_tol=0.0):
            continue
        form = Decimal(m.group(2).replace(",", "")).scaleb(int((m.group(3) or "0").replace("−", "-")))
        form = form.copy_sign(best)  # the commission's sign (-0.400 is -0.4), whatever the passage's own sign
        if len(form.as_tuple().digits) > len(best.as_tuple().digits):
            best = form
    return best


def decisive(value: float | Decimal) -> bool:
    """Whether a number typed in a program can be told from a computed one: not 0 or 1, and two digits or more."""
    return abs(float(value)) not in (0.0, 1.0) and len(_decimal(value).as_tuple().digits) >= 2


def _half_unit(value: float | Decimal) -> float:
    """Half a unit of the value's last written digit (2.3846: 0.00005)."""
    return 0.5 * 10.0 ** int(_decimal(value).as_tuple().exponent)


def withhold(text: Any, value: float | Decimal) -> str:
    """``text`` with every number that writes ``value`` (either sign: the value itself in any form, 0.4 for 0.400, or
    the value rounded to two digits or more) replaced by :data:`WITHHELD`; unchanged for a value that is not
    :func:`decisive` (withholding 0.5 would blank every 0.5). ``value`` may be :func:`written`, whose digits count."""
    text = str(text or "")
    if not decisive(value):
        return text

    def one(m: re.Match[str]) -> str:
        found = _commission.number_value(m)
        if found is None:  # an exponent no float holds: not the value
            return m.group(0)
        digits, exp = m.group(2).replace(",", ""), int((m.group(3) or "0").replace("−", "-"))
        shown = digits.replace(".", "").lstrip("0")
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        same = math.isclose(abs(found), abs(float(value)), rel_tol=1e-9, abs_tol=0.0)
        near = abs(abs(found) - abs(float(value))) <= 0.5 * 10.0 ** (exp - decimals) * (1 + 1e-9)
        return WITHHELD if same or (len(shown) >= 2 and near) else m.group(0)

    return _commission._NUMBER.sub(one, text)


def excerpt(text: str, passage: str) -> str:
    """The part of the source text the program's writer is shown, at most :data:`EXCERPT_CHARS` characters: all of it
    when short, else a little before the passage and what follows it (where a table's or a result's definitions are),
    with the text's opening first when the passage is further in."""
    if len(text) <= EXCERPT_CHARS:
        return text
    words = str(passage or "").split()[:12]
    found = re.search(r"\s+".join(map(re.escape, words)), text, re.IGNORECASE) if words else None
    start = max(0, found.start() - _BEFORE_CHARS) if found is not None else 0
    head = text[:_HEAD_CHARS] + "\n[...]\n" if start > _HEAD_CHARS else ""
    return head + text[start if head else 0:][:EXCERPT_CHARS - len(head)]


def prompt(template: Any, kv: dict[str, Any], shown: str, *, again: str = "") -> str:
    """The request for the program (``agents/known_value_program.md``), with the value withheld everywhere in it."""
    value = written(kv)
    return template.substitute(
        name=withhold(kv.get("name"), value), case=withhold(kv.get("case"), value), passage=withhold(kv.get("passage"), value),
        title=withhold((kv.get("source") or {}).get("title"), value), excerpt=withhold(shown, value), line=LINE,
        again=again or "")


_FOLD_DEPTH = 100  # deeper than this an expression is not folded (nothing is raised)
_FOLD_CHARS = 1000  # nor is one whose text is longer


def _text_of(node: ast.AST, depth: int = 0) -> str | None:
    """The text an expression of constants is worth before it runs (``"2." + "3846"``, ``"2." * 1``, ``f"{0.2}{5}"``),
    else ``None``."""
    if depth > _FOLD_DEPTH:
        return None
    out: str | None = None
    if isinstance(node, ast.Constant):
        out = node.value if isinstance(node.value, str) else None
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text_of(node.left, depth + 1), _text_of(node.right, depth + 1)
        out = left + right if left is not None and right is not None else None
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        text = _text_of(node.left, depth + 1)
        times = node.right.value if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) else None
        out = (text * times if text is not None and times is not None and 0 <= times <= _FOLD_CHARS
               and len(text) * times <= _FOLD_CHARS else None)
    elif isinstance(node, ast.JoinedStr):
        parts: list[str | None] = []
        for v in node.values:
            if not isinstance(v, ast.FormattedValue):
                parts.append(_text_of(v, depth + 1))
            elif v.format_spec is not None or v.conversion not in (-1, 115, 114):
                parts.append(None)
            elif isinstance(v.value, ast.Constant) and not isinstance(v.value.value, str):
                parts.append(repr(v.value.value) if v.conversion == 114 else str(v.value.value))
            else:
                inner = _text_of(v.value, depth + 1)
                parts.append(repr(inner) if inner is not None and v.conversion == 114 else inner)
        out = "".join(parts) if all(x is not None for x in parts) else None  # type: ignore[arg-type]
    return out if out is not None and len(out) <= _FOLD_CHARS else None


def _constants(tree: ast.AST) -> list[float]:
    """Every number a program types: its number constants and each number written in a text expression of constants
    (``float("2." + "3846")``), the whole expression and never a part of it (``"0." + "25" + "7"`` is 0.257)."""
    out: list[float] = []
    todo = [tree]
    while todo:  # not recursive: a long chain of "+" must not run out of stack
        n = todo.pop()
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            out.append(float(n.value))
        elif (text := _text_of(n)) is not None:
            out += [x for m in _commission._NUMBER.finditer(text) if (x := _commission.number_value(m)) is not None]
        else:
            todo.extend(ast.iter_child_nodes(n))
    return out


def program(reply: Any, value: float | Decimal, tolerance: float, given: str) -> tuple[str, str]:
    """``(the program, "")`` from the reply, or ``("", why)``: no fenced block, a forbidden call (reading or running
    anything, core/oracle_challenge.py), under 5 or over 400 lines, or a number within the tolerance of a
    :func:`decisive` value typed in that the request did not give (``given``: the withheld_text text it was shown)."""
    from .oracle_challenge import numeric_script

    script, why = numeric_script(reply)
    if not script:
        return "", why
    lines = len(script.splitlines())
    if not 5 <= lines <= 400:
        return "", f"the program has {lines} lines; write one of 5 to 400"
    if decisive(value):
        try:
            tree = ast.parse(script)
        except SyntaxError as e:
            return "", f"the program is not valid Python ({e.msg}, line {e.lineno})"
        typed = [x for x in _constants(tree) if abs(abs(x) - abs(float(value))) <= tolerance
                 and not _commission.number_in_text(x, given)]
        if typed:
            return "", "the program types in a number close to the value withheld; it must compute the value"
    return script, ""


def printed(stdout: str) -> tuple[list[dict[str, Any]], str]:
    """``(the routes, what it says it cannot do)`` from the program's ``KNOWN_JSON`` lines: one route per name of
    :data:`ROUTES` (its first line), so a line printed twice or under another name is never a second route."""
    routes: list[dict[str, Any]] = []
    cannot = ""
    for line in str(stdout or "").splitlines():
        if not line.startswith(LINE):
            continue
        try:
            data = json.loads(line[len(LINE):])
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        if str(data.get("cannot") or "").strip():
            cannot = " ".join(str(data["cannot"]).split())[:400]
        elif ((v := _number(data.get("value"))) is not None and (name := str(data.get("route") or "").strip().lower()) in ROUTES
              and name not in {r["route"] for r in routes}):
            routes.append({"route": name, "value": v, "error": abs(_number(data.get("error")) or 0.0),
                           "how": " ".join(str(data.get("how") or "").split())[:300]})
    return routes, cannot


def _g(x: float) -> str:
    return f"{x:.6g}"


def judge(routes: list[dict[str, Any]], value: float | Decimal, tolerance: float, bound: str = "") -> tuple[str, str]:
    """``(verdict, why)``: ``match``, ``no_match`` or ``cannot_judge``. Two routes of one program disagree when they are
    further apart than three times their combined error (plus half a unit of the value's last digit); a route reproduces
    the value within the larger of the tolerance and three times its own error, and a limit (``bound``: ``at_least`` /
    ``at_most``) when it is not beyond that on the wrong side: any number above a floor agrees with it, so a floor's match
    says only that the result does not fall short. One route alone is a match only for a :func:`decisive` value."""
    def beyond(r: dict[str, Any]) -> bool:
        return _beyond(r, value, tolerance, bound)

    for a, b in combinations(routes, 2):
        if _apart(a, b, value):
            said = (f"its {a['route']} route gives {_g(a['value'])} (error {_g(a['error'])}) and its "
                    f"{b['route']} route {_g(b['value'])} (error {_g(b['error'])}), further apart than their errors")
            if bound and not any(beyond(r) for r in routes):  # both within the limit: nothing found against it
                return "cannot_judge", f"{said}, though neither is beyond the limit {_g(float(value))}"
            return "no_match", said

    off = [r for r in routes if beyond(r)]
    if off:
        r = off[0]
        return "no_match", (f"its {r['route']} route gives {_g(r['value'])} (error {_g(r['error'])}), not "
                            f"{_commission.stated(float(value), tolerance, bound)}")
    said = ", ".join(f"{r['route']} {_g(r['value'])}" for r in routes)
    if len(routes) < 2 and not decisive(value):
        return "cannot_judge", f"one route only ({said}), and the value is too round to tell a computed number from a typed one"
    if bound:
        return "match", f"{bound.replace('_', ' ')} {_g(float(value))} within {_g(tolerance)}, as the source states: {said}"
    return "match", f"reproduced: {said}"


def _beyond(r: dict[str, Any], value: float | Decimal, tolerance: float, bound: str) -> bool:
    """Whether route ``r`` is beyond the value (or, for a ``bound``, beyond it on the wrong side) by more than the
    larger of the tolerance and three times its own error."""
    gap = r["value"] - float(value)
    side = -gap if bound == "at_least" else gap if bound == "at_most" else abs(gap)
    return side > max(tolerance, 3 * r["error"])


def _apart(a: dict[str, Any], b: dict[str, Any], value: float | Decimal) -> bool:
    """Whether two routes of one program are further apart than three times their combined error (plus half a unit of
    the value's last digit)."""
    return abs(a["value"] - b["value"]) > 3 * math.hypot(a["error"], b["error"]) + _half_unit(value)


def _rests_on(routes: list[dict[str, Any]], value: float | Decimal, tolerance: float, bound: str) -> set[str]:
    """The routes a program's ``no_match`` rests on: every route when two of them disagree, else those beyond."""
    if any(_apart(a, b, value) for a, b in combinations(routes, 2)):
        return {r["route"] for r in routes}
    return {r["route"] for r in routes if _beyond(r, value, tolerance, bound)}


def agree(first: list[dict[str, Any]], second: list[dict[str, Any]], value: float | Decimal, tolerance: float,
          bound: str = "") -> tuple[bool, str]:
    """``(whether two programs give the same numbers, what was compared or what is missing)``. Every route either
    program's ``no_match`` rests on must be given by the other one too, and each route both give must agree within the
    larger of the tolerance and three times their combined error: a route one program alone gives is compared with
    nothing, so a precise number the other program never computed is not taken as confirmed by a noisy one it did."""
    by1, by2 = {r["route"]: r for r in first}, {r["route"]: r for r in second}
    shared = [n for n in by1 if n in by2]
    need = _rests_on(first, value, tolerance, bound) | _rests_on(second, value, tolerance, bound)
    missing = sorted(need - set(shared))
    if missing:
        not_second, not_first = [n for n in missing if n in by1], [n for n in missing if n in by2]
        said = ([f"did not compute it by the {' and '.join(not_second)} route"] if not_second else []) + (
            [f"computed it by the {' and '.join(not_first)} route, which the first did not"] if not_first else [])
        return False, "; ".join(said)
    apart = [n for n in shared if abs(by1[n]["value"] - by2[n]["value"])
             > max(tolerance, 3 * math.hypot(by1[n]["error"], by2[n]["error"]))]
    if apart or not shared:
        return False, "gave other numbers"
    return True, f"the same numbers by the {' and '.join(shared)} route"


def _source_text(quest_root: Path, name: str) -> str:
    from . import pdf_text

    path = Path(quest_root) / "inputs" / "papers" / name
    try:
        return ((pdf_text.extract(path.read_bytes()).text or "") if path.suffix.lower() == ".pdf"
                else path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return ""


_ANY_NUMBER = re.compile(r"\.?\d+(?:[.,]\d+)*(?:[eE][-+]?\d+)?|[¼-¾⅐-⅞]")  # every digit run in an error line, even inside a name


Left = Callable[[], "float | None"]  # what is left of the check's time budget, in seconds; None: no budget


def _no_left() -> float | None:
    return None


async def _written(kv: dict[str, Any], shown: str, *, template: Any, ask: Ask, second: bool, value: Any,
                   tolerance: float, given: str, note: str, tries: int = 2,
                   left: Left = _no_left) -> tuple[str, str, bool, bool]:
    """A usable program for one value: asked, and (with ``tries=2``) once more with the reason when the reply cannot
    be used. Returns ``(script, why, unasked, time_cut)``; ``script`` is ``""`` when none could be had. With a time
    budget (``left``) each request may take what is left of it, and none is sent with under :data:`FLOOR_S` left: the
    program is then ``unasked`` and ``time_cut``."""
    from .provider import CallOutOfTime

    script, why = "", ""
    for _ in range(tries):
        room = left()
        if room is not None and room < FLOOR_S:
            return "", TIME_CUT, True, True
        try:
            text = prompt(template, kv, shown, again=note)
            reply = await (ask(text, second) if room is None else ask(text, second, room))
        except CallOutOfTime:  # the request took the rest of the budget: it was stopped, the value goes on unconfirmed
            return "", f"{TIME_CUT} (the request for the program was stopped at the time left)", True, True
        except Exception as e:  # noqa: BLE001 -- a program that could not be had leaves the value unconfirmed
            return "", f"the program could not be asked for ({str(e)[:160] or type(e).__name__})", True, False
        script, why = program(reply, value, tolerance, given)
        if script:
            return script, "", False, False
        note = (f"{_SECOND} " if second else "") + f"Your last reply could not be used: {why}. Write the program again."
    return "", f"no usable program after {'two requests' if tries == 2 else 'one request'} ({why})", False, False


# FI runs each program through this wrapper of its own: the program runs unchanged (as ``__main__``), and when it ends
# without an error FI prints the ``CASE`` it ran with, as the values it held then, so the case shown to the plan is the
# one the program used, never a reading of its code.
_CASE_LINE = "KNOWN_CASE:"
_WRAPPER = """import json as _fi_json
import sys as _fi_sys
import types as _fi_types

_FI_SOURCE = {source!r}
_fi_main = _fi_types.ModuleType("__main__")
_fi_main.__file__ = {name!r}
_fi_sys.modules["__main__"] = _fi_main
_fi_sys.argv[0] = {name!r}
_FI_GLOBALS = _fi_main.__dict__


def _fi_plain(x, depth=0):
    if depth > 8:
        return repr(x)
    if isinstance(x, dict):
        return {{str(k): _fi_plain(v, depth + 1) for k, v in x.items()}}
    if isinstance(x, (list, tuple, set)):
        return [_fi_plain(v, depth + 1) for v in x]
    if isinstance(x, (bool, int, float, str)) or x is None:
        return x
    if hasattr(x, "tolist"):
        return _fi_plain(x.tolist(), depth + 1)
    return repr(x)


try:
    exec(compile(_FI_SOURCE, {name!r}, "exec"), _FI_GLOBALS)
except SystemExit as _fi_exit:
    _fi_code = _fi_exit.code
else:
    _fi_code = 0
if _fi_code in (0, None) and isinstance(_FI_GLOBALS.get("CASE"), dict):
    try:  # nothing FI does here may change how the program ended
        _fi_line = {line!r} + " " + _fi_json.dumps(_fi_plain(_FI_GLOBALS["CASE"]))
        _fi_sys.stdout.write("\\n" + _fi_line + "\\n")
        _fi_sys.stdout.flush()
    except Exception:
        pass
_fi_sys.exit(_fi_code)
"""
_CASE_CHARS = 3000  # the most of a program's case the plan is shown; a longer one is not shown (never cut)


def case_notes(script: str) -> list[str]:
    """The comments the program wrote inside its top-level ``CASE = {...}`` (what each parameter is: "fraction,
    mean, loading, noise sd"), which the values FI records cannot carry; only text, never code."""
    import io
    import tokenize

    try:
        tree = ast.parse(script)
    except (SyntaxError, ValueError):
        return []
    node = next((n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CASE"), None)
    if node is None:
        return []
    notes: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(script).readline):
            if tok.type == tokenize.COMMENT and node.lineno <= tok.start[0] <= (node.end_lineno or node.lineno):
                text = " ".join(tok.string.lstrip("#").split())
                if text:
                    notes.append(text[:200])
    except (tokenize.TokenError, SyntaxError):
        return []
    return notes[:20]


def _case_used(stdout: str, marker: str) -> tuple[dict[str, Any] | None, str]:
    """``(the CASE the program ran with, the output without FI's line for it)``: the line is the last one under this
    run's ``marker``, which holds a random part the program never sees, so a program cannot print one itself."""
    text = str(stdout or "")
    at = text.rfind("\n" + marker)
    if at < 0:
        return None, text
    end = text.find("\n", at + 1)
    line = text[at + 1 + len(marker):end if end >= 0 else len(text)]
    try:
        data = json.loads(line)
    except ValueError:
        data = None
    return (data if isinstance(data, dict) else None), text[:at] + (text[end + 1:] if end >= 0 else "")


async def _ran(path: Path, script: str, execute: Execute, left: Left = _no_left) -> dict[str, Any]:
    """The program written to ``path`` and run (through FI's wrapper, :data:`_WRAPPER`): what it printed, its exit
    code, the ``CASE`` it ran with (``case_used``, when it ended without an error) and, when it stopped with an error,
    the last line of that error. With a time budget (``left``) the run is held to what is left of it, and is not started
    with under :data:`FLOOR_S` left; a run not started, one that did not end well and used the budget up, and one that
    ended after the budget (whatever it printed) are ``_time_cut``: never judged a match."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    wrapper = path.with_name(f"{path.stem}_run{path.suffix}")
    marker = f"{_CASE_LINE}{secrets.token_hex(8)}:"
    wrapper.write_text(_WRAPPER.format(source=script, name=path.name, line=marker), encoding="utf-8")
    room = left()
    if room is not None and room < FLOOR_S:  # no time to run it: not started, run by a later pass with the time
        return {"program": path.name, "sha256": _commission.sha256(path), "returncode": None, "stdout_tail": "",
                "routes": [], "not_run": True, "_cannot": "", "_failed": "not run", "_time_cut": True}
    code, out, err = await (execute(wrapper) if room is None else execute(wrapper, room))
    after = left()
    cut = room is not None and after is not None and (after <= 0.0 or (code != 0 and after < 1.0))
    case, out = _case_used(out, marker)
    routes, cannot = printed(out)
    failed = (err or "").strip().splitlines()[-1][:200] if (err or "").strip() else f"exit code {code}"
    return {"program": path.name, "sha256": _commission.sha256(path), "returncode": code, "stdout_tail": out[-1500:],
            "routes": routes, **({"case_used": case, "case_notes": case_notes(script)} if case is not None else {}),
            "_cannot": cannot,
            "_failed": failed, "_time_cut": cut}


def _settled(ran: dict[str, Any], value: Any, tolerance: float, bound: str) -> dict[str, Any]:
    """The verdict on one run program; a program that stopped with an error is not judged on what it printed before."""
    ran = dict(ran)
    cannot, failed, code, routes = ran.pop("_cannot"), ran.pop("_failed"), ran["returncode"], ran["routes"]
    if ran.pop("_time_cut", False):  # stopped at the end of the check's time: says nothing of the value or the program
        how = ("the program was not run: too little of the check's time was left" if ran.get("not_run") else
               "the program's run was stopped at the time left" if code != 0 else
               "the program's run ended after the check's time")
        return {**ran, "routes": [], "printed_before_it_stopped": routes, "verdict": "cannot_judge",
                "why": f"{TIME_CUT} ({how})", "unasked": True, "time_cut": True}
    if code != 0 or not routes:
        why = (f"the program stopped with an error ({failed}); what it printed before is not judged" if code != 0 else
               f"the program says the text does not give what it needs: {cannot}" if cannot else
               f"the program printed no `{LINE}` value ({failed})")
        return {**ran, "routes": [], "printed_before_it_stopped": routes if code != 0 else [], "verdict": "cannot_judge",
                "why": why, "crashed": code != 0 or not cannot}
    verdict, why = judge(routes, value, tolerance, bound)
    return {**ran, "verdict": verdict, "why": why}


async def _program(kv: dict[str, Any], shown: str, path: Path, *, template: Any, ask: Ask, execute: Execute,
                   second: bool, left: Left = _no_left) -> dict[str, Any]:
    """One program for one value: asked (once more, with the reason, when it cannot be used), run, and judged. A
    program that stops with an error is written once more (one request), told only the last line of that error with
    every number in it taken out (a number the program computed is not shown to the model that writes it again): a
    function the installed library no longer has, or an overflow, leaves the value unjudged though the method is
    sound; the record of the program that stopped is kept whole under ``stopped_first``."""
    value, tolerance, bound = written(kv), float(kv["tolerance"]), _commission.bound_of(kv)
    given = " ".join(withhold(kv.get(k), value) for k in ("case", "passage")) + " " + withhold(shown, value)
    how = dict(template=template, ask=ask, second=second, value=value, tolerance=tolerance, given=given, left=left)
    script, why, unasked, cut = await _written(kv, shown, note=_SECOND if second else "", **how)
    if not script:
        return {"verdict": "cannot_judge", "why": why, **({"unasked": True} if unasked else {}),
                **({"time_cut": True} if cut else {})}
    ran = await _ran(path, script, execute, left)
    if ran["returncode"] == 0 or ran["_time_cut"]:
        return _settled(ran, value, tolerance, bound)
    stopped = _settled(ran, value, tolerance, bound)
    error = _ANY_NUMBER.sub("<number>", ran["_failed"])
    note = ((f"{_SECOND} " if second else "") + f"Your last program stopped with an error before it finished: {error}. "
            "Write the program again so that it runs to the end with the installed libraries.")
    script, why, _, cut = await _written(kv, shown, note=note, tries=1, **how)
    if not script:
        if cut:  # cut for time: never kept as done, so a later pass with the time writes it again
            return {**stopped, "verdict": "cannot_judge", "why": f"{stopped['why']}; not written once more: {why}",
                    "unasked": True, "time_cut": True}
        return {**stopped, "why": f"{stopped['why']}; written once more, the reply could not be used ({why})"}
    again = _settled(await _ran(path.with_name(f"{path.stem}_again{path.suffix}"), script, execute, left), value,
                     tolerance, bound)
    return {**again, "stopped_first": stopped}


async def _one(kv: dict[str, Any], text: str, folder: Path, **how: Any) -> dict[str, Any]:
    out = {"name": kv["name"], "value": float(kv["value"]), "tolerance": float(kv["tolerance"]), "case": kv["case"],
           "passage": kv["passage"], "source": kv["source"], "programs": [],
           **({"bound": _commission.bound_of(kv)} if _commission.bound_of(kv) else {})}
    if not decisive(written(kv)):  # 0, 1, 0.5: no text can be shown without it, so no program would be blind to it
        return {**out, "verdict": "cannot_judge",
                "why": "too common a number to hide from the program's writer (one digit, or 0 or 1), so it is not computed"}
    shown = excerpt(text, str(kv["passage"]))
    if len(_LOST_EQUATION.findall(shown)) >= 2:
        return {**out, "verdict": "cannot_judge", "why": "the full text lost its equations (numbered rows with no formula)"}
    left: Left = how.get("left") or _no_left
    room = left()
    if room is not None and room < FLOOR_S:  # no time for a program: not started, computed by a later pass with the time
        return {**out, "verdict": "cannot_judge", "why": TIME_CUT, "time_cut": True}
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", str(kv["name"]))[:60] or "value"
    first = await _program(kv, shown, folder / f"{slug}_1.py", second=False, **how)
    out["programs"].append(first)
    if first.get("time_cut"):  # cut for time: never a verdict on the value
        return {**out, "verdict": "cannot_judge", "why": first["why"], "time_cut": True}
    if first["verdict"] != "no_match" and not first.get("crashed"):
        return {**out, "verdict": first["verdict"], "why": first["why"]}
    second = await _program(kv, shown, folder / f"{slug}_2.py", second=True, **how)  # never shown the first's output
    out["programs"].append(second)
    if second.get("time_cut"):  # the second program was cut for time: the first alone confirms nothing
        return {**out, "verdict": "cannot_judge", "time_cut": True,
                "why": f"a first program {'gave no value' if first.get('crashed') else 'did not reproduce it'} "
                       f"({first['why']}); a second one: {second['why']}"}
    if first.get("crashed"):  # a program that gave no value says nothing of the value: the second one decides alone
        return {**out, "verdict": "match" if second["verdict"] == "match" else "cannot_judge",
                "why": f"a first program gave no value ({first['why']}); a second one: {second['why']}"}
    same, compared = (agree(first["routes"], second["routes"], written(kv), out["tolerance"], out.get("bound", ""))
                      if second["verdict"] == "no_match" else (False, "gave other numbers"))
    if same:  # a model's derivation, twice, is still not validation: the source's value stands, unconfirmed
        return {**out, "verdict": "cannot_judge", "computed_other": True,
                "why": (f"{first['why']}; a second, independent program gives {compared}; FI's own programs do not "
                        "overrule the source, so its value is used, not confirmed")}
    met, missed = (("found it within the limit", "found it beyond the limit") if out.get("bound") else
                   ("reproduced it", "did not reproduce it"))
    said = (met if second["verdict"] == "match" else
            f"{compared} ({second['why']})" if compared != "gave other numbers" else
            "gave other numbers" if second.get("routes") else f"could not compute it ({second['why']})")
    return {**out, "verdict": "cannot_judge",
            "why": f"a first program {missed} ({first['why']}), and a second, independent one {said}"}


async def check(data: dict[str, Any], quest_root: Path, *, template: Any, ask: Ask, execute: Execute,
                budget_s: float | None = None) -> dict[str, Any]:
    """Every known value of the commission ``data`` computed and judged, recorded in ``.fi/known_values.json`` as each
    one is done; a value already recorded for the same commission is read back instead (a resume asks nothing again for
    it). A value whose program could not be asked for is not kept, so the next pass asks again.

    ``budget_s``: the most the whole check may take (a commission's hours, :data:`SHARE`); ``None``: no limit. Each
    request is then given what is left of it (``ask(prompt, second, deadline_s)``) and each run too (``execute(path,
    limit_s)``); a value whose program was cut, or not started for want of time, is ``time_cut``: unconfirmed, recorded
    so the quality report says it was not computed, and computed again by a later pass (never read back as done)."""
    path = Path(quest_root) / ".fi" / RECORD
    sha = _commission.recorded_sha(Path(quest_root))
    try:
        kept = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        kept = None
    done = ({str(v.get("name")): _current(v) for v in kept.get("values") or [] if isinstance(v, dict)}
            if isinstance(kept, dict) and sha and kept.get("commission_sha256") == sha else {})
    end = None if budget_s is None else time.monotonic() + max(0.0, float(budget_s))

    def left() -> float | None:
        return None if end is None else max(0.0, end - time.monotonic())

    names = _commission.staged_names(data)
    texts = {raw: _source_text(Path(quest_root), name) for raw, name in names.items()}
    folder = Path(quest_root) / ".fi" / "known_values"
    values: list[dict[str, Any]] = []
    for kv in data.get("known_values") or []:
        value = done.get(str(kv["name"]))
        if value is None or value.get("time_cut"):  # one cut for time is computed again, when there is the time
            value = await _one(kv, texts.get(str(kv["source"]["file"]), ""), folder, template=template, ask=ask,
                               execute=execute, left=left)
        values.append(value)
        # Kept beside every value already on disk; one cut for time too (the quality report says so), though it is
        # computed again by the next pass; one whose program could not be asked for is not.
        if value.get("time_cut") or not any(p.get("unasked") for p in value["programs"]):
            done[str(kv["name"])] = value
            order = [str(k["name"]) for k in data.get("known_values") or []]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"commission_sha256": sha, "at": time.time(),
                                        "values": [done[n] for n in order if n in done]}, indent=1, default=str),
                            encoding="utf-8")
    return {"commission_sha256": sha, "at": time.time(), "values": values}


def _current(v: dict[str, Any]) -> dict[str, Any]:
    """A recorded value as this FI records it: a ``no_match`` an older FI recorded (two programs that agreed against
    the commission, then a stop) reads as what it is now, unconfirmed with ``computed_other``."""
    return {**v, "verdict": "cannot_judge", "computed_other": True} if v.get("verdict") == "no_match" else v


def computed_other(record: dict[str, Any] | None) -> list[str]:
    """One sentence per known value two of FI's programs both did not confirm in the same way, for the quality report:
    the value goes on unconfirmed, and this is where what the programs found is said. A value recorded without its
    name, number or tolerance is left out."""
    out = []
    for v in (record or {}).get("values") or []:
        v = _current(v) if isinstance(v, dict) else {}
        value, tolerance = _number(v.get("value")), _number(v.get("tolerance"))
        if not v.get("computed_other") or v.get("name") is None or value is None or tolerance is None:
            continue
        out.append(f"FI's two programs did not confirm the known value {v['name']!r} (the commission's "
                   f"{_commission.stated(value, tolerance, v.get('bound') or '')}), in the same way, so it is used "
                   f"unconfirmed: {v.get('why') or 'no reason recorded'}")
    return out


def not_computed_for_time(record: dict[str, Any] | None) -> list[str]:
    """One sentence per known value FI did not finish computing because the study's time was kept for its run, for the
    quality report: the value goes on unconfirmed, as the commission states it."""
    out = []
    for v in (record or {}).get("values") or []:
        if not isinstance(v, dict) or not v.get("time_cut") or v.get("name") is None:
            continue
        value, tolerance = _number(v.get("value")), _number(v.get("tolerance"))
        stated = (f" (the commission's {_commission.stated(value, tolerance, v.get('bound') or '')})"
                  if value is not None and tolerance is not None else "")
        out.append(f"FI did not finish computing the known value {v['name']!r}{stated} from its source before the "
                   f"plan: the study's time was kept for its run, so it is used unconfirmed: {v.get('why') or TIME_CUT}")
    return out


def _matched(v: dict[str, Any]) -> dict[str, Any] | None:
    """The program that confirmed the known value ``v`` (the one written again after an error, when it was)."""
    if v.get("verdict") != "match":
        return None
    return next((p for p in reversed(v.get("programs") or []) if p.get("verdict") == "match"), None)


# A limit (``at_least`` / ``at_most``) is met by any number on its right side, so a code that changed the source's
# construction (its own fitted parameters, a cut-off sum) passes the limit's check as easily as the source's own does. FI
# then also checks the code against its own computation of the source's construction: the value of FI's most precise
# route, when its error is small (three of them at most PRECISE of the value) and every other route as precise agrees.
SOURCE_CONSTRUCTION = " (the source's construction)"
PRECISE = 1e-3
RELATIVE = 1e-4  # the check's least tolerance, relative to FI's value (and never under the commission's own)


def _route(r: Any) -> tuple[float, float] | None:
    """``(value, error)`` of a recorded route, or ``None`` when it gave no finite, non-zero value."""
    x = _number(r.get("value")) if isinstance(r, dict) else None
    if x is None or not math.isfinite(x) or x == 0:
        return None
    err = _number(r.get("error"))
    return x, (abs(err) if err is not None and math.isfinite(err) else 0.0)


def _precise(x: float, err: float) -> bool:
    """Three of the route's own errors at most :data:`PRECISE` of its value."""
    return 3 * err <= PRECISE * abs(x)


def _disputes(r: tuple[float, float], x: float, tol: float) -> bool:
    """Whether FI's route ``r`` (of any program that ran, ``no_match`` and beyond the limit included) disputes the value
    ``x``: further from it than the larger of the tolerance and three of its own errors. Only a precise route counts: a
    route whose own error is beyond :data:`PRECISE` (a finite-size or truncated estimate beside a precise one, measured
    on the stored studies) is not held against a precise value. Counting it too (drop the first line) would remove the
    value wherever a program's two routes disagree."""
    if not _precise(*r):
        return False
    return abs(r[0] - x) > max(tol, 3 * r[1])


def construction_value(v: Any) -> dict[str, Any] | None:
    """FI's own computation of the source's construction for the recorded known value ``v`` given as a limit:
    ``{"value", "error", "tolerance", "route", "case_used"}``, else ``None`` (a value the result should equal, one cut for
    time or computed as another number by two programs, no program of FI's that ran at the source's case with a precise
    route, or FI's own routes disputing it). A route can give the value when its program was not ``no_match``, it ran
    with a ``case_used``, it is not beyond the limit and it is :func:`_precise`; the most precise gives it. Any route of
    any program that ran that :func:`_disputes` it gives none. The tolerance is the larger of :data:`RELATIVE` of the
    value, three of the largest error of the routes that could give it, and the commission's own tolerance."""
    if not isinstance(v, dict):
        return None
    v = _current(v)
    bound = _commission.bound_of(v)
    value, tolerance = _number(v.get("value")), _number(v.get("tolerance"))
    if not bound or value is None or tolerance is None or v.get("time_cut") or v.get("computed_other"):
        return None
    found: list[tuple[float, float, str, dict[str, Any]]] = []
    every: list[tuple[float, float]] = []
    for p in v.get("programs") or []:
        if not isinstance(p, dict):
            continue
        case = p.get("case_used")
        for r in p.get("routes") or []:
            got = _route(r)
            if got is None:
                continue
            every.append(got)
            if (isinstance(case, dict) and case and p.get("verdict") != "no_match" and _precise(*got)
                    and not _beyond({"value": got[0], "error": got[1]}, value, tolerance, bound)):
                found.append((*got, str(r.get("route") or ""), case))
    if not found:
        return None
    x, err, route, case = min(found, key=lambda f: f[1])
    tol = max(RELATIVE * abs(x), 3 * max(f[1] for f in found), abs(tolerance))
    if any(_disputes(r, x, tol) for r in every):
        return None
    return {"value": x, "error": err, "tolerance": tol, "route": route, "case_used": case}


def construction_name(name: Any) -> str:
    """The name of FI's check of a known value against its own computation of the source's construction."""
    return f"{str(name).strip()}{SOURCE_CONSTRUCTION}"


def _quantity(measure: Any, value: float, bound: str, tolerance: float = 0.0) -> str | None:
    """The quantity a limit's check measures (its measure without FI's wrap or a shortfall the plan wrote itself)."""
    inner = unwrap(measure, value, bound)
    if inner is None or not already_beyond(inner, value, bound, tolerance):
        return inner
    names = {n.id for n in ast.walk(ast.parse(inner, mode="eval")) if isinstance(n, ast.Name) and n.id not in _SAFE_CALLS}
    return names.pop() if len(names) == 1 else None


def _construction_check(kv: dict[str, Any], plan_check: dict[str, Any], found: dict[str, Any], where: str) -> dict[str, Any] | None:
    """FI's check of the plan's check of the limit ``kv`` against FI's own value ``found`` (:func:`construction_value`):
    the plan's case and quantity, FI's number and tolerance; ``None`` when the plan's check has no case or no measure."""
    case = plan_check.get("case")
    quantity = _quantity(plan_check.get("measure"), float(kv["value"]), _commission.bound_of(kv), float(kv["tolerance"]))
    if not isinstance(case, dict) or not case or not quantity:
        return None
    from .oracle_check import _KIND_KEYS, _REFERENCE_KEYS

    kept_keys = {k: v for k, v in plan_check.items()
                 if k not in (*_KIND_KEYS, *_REFERENCE_KEYS, "name", "check", "expected", "expected_formula", "tolerance",
                              "tolerance_mode", "measure", "bound", "case")}
    return {"name": construction_name(kv["name"]),
            "check": f"the quantity of the check {str(plan_check.get('name') or kv['name'])!r}, at the same case, "
                     "compared with FI's own computation of the source's construction",
            **kept_keys, "case": dict(case), "measure": quantity, "kind": "published_value",
            "expected": float(found["value"]), "tolerance": float(found["tolerance"]), "tolerance_mode": "absolute",
            "reference": f"{where}: FI's own computation of the source's construction (a program FI ran before the plan, "
                         "with the source's parameters as the source gives them), not a value the source prints"}


def record_of(quest_root: Path) -> dict[str, Any] | None:
    """The quest's ``.fi/known_values.json`` when it was made for the quest's own commission, else ``None``."""
    path = Path(quest_root) / ".fi" / RECORD
    try:
        record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None
    sha = _commission.recorded_sha(Path(quest_root))
    return record if isinstance(record, dict) and sha and record.get("commission_sha256") == sha else None


def construction_checks(quest_root: Path) -> dict[str, dict[str, Any]]:
    """``{check name: {"known_value", "value", "tolerance", "case_used"}}``: the checks :func:`fill_checks` adds for the
    quest's commission and known-value record, as the known-answer gate reads them (from those two, never from a word of
    the plan)."""
    staged = _commission.staged_path(Path(quest_root))
    record = record_of(quest_root)
    if record is None or not staged.is_file():
        return {}
    try:
        data = _commission.read(staged)
    except _commission.CommissionRefused:
        return {}
    by = {_fold(v.get("name")): v for v in record.get("values") or [] if isinstance(v, dict)}
    out: dict[str, dict[str, Any]] = {}
    for kv in data.get("known_values") or []:
        found = construction_value(by.get(_fold(kv.get("name")))) if _commission.bound_of(kv) else None
        if found is not None:
            out[construction_name(kv["name"])] = {"known_value": str(kv["name"]), **found}
    return out


def repair_note(name: str, measured: Any, own: dict[str, Any], *, numbers: bool = True) -> str:
    """What a repair of the code is told about a failing check of FI's own computation of the source's construction
    (``own``: an entry of :func:`construction_checks`): at the check's case the code gives Y, FI's program computed X with
    the source's parameters, and the model must take those parameters as the source gives them and compute the value
    whole. ``numbers`` False (the coding agent, which never sees a check's expected value): without Y and X, with the
    parameters."""
    case = json.dumps(own.get("case_used") or {}, default=str)
    if numbers:
        y = _number(measured)
        said = (f"At the case of the check {name!r} the code gives {_g(y) if y is not None else 'no number'}; FI's "
                f"program computed {_g(float(own['value']))} for the source's own construction, with the parameters "
                f"{case}.")
    else:
        said = (f"The check {name!r} compares the code, at its case, with FI's own computation of the source's "
                f"construction, which FI's program made with the parameters {case}, and the code does not reproduce it.")
    return (said + " The model must use the source's parameters as the source gives them (never fitted, searched or "
            "chosen by the code) and compute the value without cutting off any part of it (no sum, integral, tail or "
            "range stopped early).")


def plan_block(record: dict[str, Any] | None) -> str:
    """What FI's own computation of each known value found, for the plan's model: for a confirmed value, also the case
    the program ran with (``case_used``: the source's parameters, as values) and how, so that the plan's model can
    take that case (a model that cannot reach the source's construction can never reproduce the value)."""
    values = (record or {}).get("values") or []
    if not values:
        return ""
    lines = ["\n\nWHAT FI COMPUTED OF THE KNOWN VALUES (before this plan, each from its source, by a program FI ran)"]
    for v in values:
        said = (f"{str(v['bound']).replace('_', ' ')} " if v.get("bound") else "") + _g(v["value"])
        lines.append(f"- {v['name']!r} ({said}): " + (
            f"confirmed: {v['why']}" if v["verdict"] == "match" else f"not confirmed by FI's own computation: {v['why']}"))
        program = _matched(v) or {}
        case = program.get("case_used")
        shown = json.dumps(case) if isinstance(case, dict) and case else ""
        notes = [str(n) for n in program.get("case_notes") or []]
        if shown and len(shown) + sum(len(n) for n in notes) <= _CASE_CHARS:
            hows = "; ".join(f"{r['route']}: {r['how']}" for r in program.get("routes") or [] if r.get("how"))
            lines.append("  The case FI's program computed it at (its CASE, the source's parameters, as it ran):\n"
                         f"    {shown}"
                         + "".join(f"\n    (the program's note: {n})" for n in notes)
                         + (f"\n  How: {hows}" if hows else "")
                         + "\n  The study's model must be able to take this case, every parameter of it, so that the"
                           " check of this value runs on the source's own construction.")
    return "\n".join(lines) + "\n"


def _fold(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()


def check_names(data: Any) -> set[str]:
    """The folded names of the checks FI writes the numbers of (:func:`fill_checks`): one per known value and per ordered
    check of the commission ``data``. A limit's check under such a name keeps an expected value only with a measure, an
    ordered check with no measure keeps none, and an ask for a check's numbers admits no measure, so a plan's answer cannot
    complete one that has none: the gate sets such a check aside, without asking."""
    if not isinstance(data, dict):
        return set()
    return {_fold(kv.get("name")) for kv in _commission.pinned(data) if str(kv.get("name") or "").strip()}


def labels(literature: list[Any], data: dict[str, Any], audience: str = "external") -> dict[str, str]:
    """Each supplied full text (its commission file) -> its label in the literature, numbered for ``audience`` as the
    paper's References are (``engine_base.build_references``: the same list)."""
    from .engine_base import _labelled_sources

    by_name = {name: raw for raw, name in _commission.staged_names(data).items()}
    return {by_name[Path(str(meta.get("path") or "")).name]: label
            for label, meta, _item in _labelled_sources(literature, audience)
            if meta.get("source") == "user_supplied" and Path(str(meta.get("path") or "")).name in by_name}


def wrap(measure: str, value: float, bound: str) -> str:
    """The number FI checks for a known value given as a limit: how far ``measure`` falls beyond ``value`` on the wrong
    side (``max(0, value - (measure))`` for ``at_least``, ``max(0, (measure) - value)`` for ``at_most``), 0 when it
    does not."""
    from .oracle_forms import _literal

    lit = _literal(value)
    return f"max(0, {lit} - ({measure}))" if bound == "at_least" else f"max(0, ({measure}) - {lit})"


def unwrap(measure: Any, value: float, bound: str) -> str | None:
    """The quantity a check measures, with FI's own :func:`wrap` for this limit taken off (a plan written again keeps
    the form FI gave it, which must not be wrapped twice); ``None`` when there is no measure."""
    text = measure.strip() if isinstance(measure, str) else ""
    if not text:
        return None
    try:
        body = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError):
        return text
    if (isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == "max" and not body.keywords
            and len(body.args) == 2 and isinstance(body.args[0], ast.Constant) and body.args[0].value == 0
            and isinstance(body.args[1], ast.BinOp) and isinstance(body.args[1].op, ast.Sub)):
        left, right = body.args[1].left, body.args[1].right
        if bound == "at_least" and _same(left, value):
            return _unclip(ast.unparse(right), value)
        if bound == "at_most" and _same(right, value):
            return _unclip(ast.unparse(left), value)
    return _unclip(text, value)


_SAFE_CALLS = {"abs": abs, "max": max, "min": min}


def already_beyond(measure: str, value: float, bound: str, tolerance: float = 0.0) -> bool:
    """Whether ``measure`` already gives how far its one quantity falls beyond the limit ``value`` (0 on the right side,
    more on the wrong one), however the plan wrote it (``max(0.25 - k, 0)``, ``(abs(0.25 - k) + (0.25 - k)) / 2``): FI
    evaluates it on both sides of the limit instead of reading its form, near it (``tolerance``, the limit's own: a plan may
    write the limit with more digits than the commission rounds it to) and far from it. A measure of more than one name, or with
    anything but arithmetic, ``abs``, ``max`` and ``min`` in it, is not judged so (``False``: it is wrapped)."""
    try:
        tree = ast.parse(measure, mode="eval")
    except (SyntaxError, ValueError):
        return False
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in _SAFE_CALLS) or node.keywords:
                return False
        elif isinstance(node, ast.Name):
            if node.id not in _SAFE_CALLS:
                names.add(node.id)
        elif not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.operator, ast.unaryop,
                                   ast.Load)):
            return False
    if len(names) != 1:
        return False
    name = names.pop()
    near = max(abs(tolerance), 1e-9 * max(1.0, abs(value)))
    far = max(abs(value) * 0.5, 2 * near, 1e-6)
    code = compile(tree, "<measure>", "eval")

    def at(x: float) -> float | None:
        try:
            out = eval(code, {"__builtins__": {}, **_SAFE_CALLS}, {name: x})  # noqa: S307 -- arithmetic only, checked above
        except (ArithmeticError, TypeError, ValueError):
            return None
        return float(out) if isinstance(out, (int, float)) and math.isfinite(float(out)) else None

    side = 1.0 if bound == "at_least" else -1.0
    right, wrong = [at(value + side * d) for d in (near, far)], [at(value - side * d) for d in (near, far)]
    return (all(x is not None and abs(x) <= 1e-12 * max(1.0, abs(value)) for x in right)
            and all(x is not None and x > 0 for x in wrong))


def _same(node: ast.AST, value: float) -> bool:
    """Whether ``node`` is the number ``value`` written as a constant (a negative one is a minus sign before it)."""
    sign = 1.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign, node = (-1.0 if isinstance(node.op, ast.USub) else 1.0), node.operand
    return (isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
            and math.isclose(sign * float(node.value), value, rel_tol=1e-12, abs_tol=0.0))


def _unclip(text: str, value: float) -> str:
    """``text`` with an outer ``min(x, value)`` or ``max(x, value)`` taken off: a quantity already clipped at the limit
    cannot show it crossed it (``min(x, 0.25)`` is never above 0.25), so the limit is checked on ``x`` itself."""
    try:
        body = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError):
        return text
    if (isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id in ("min", "max")
            and not body.keywords and len(body.args) == 2):
        a, b = body.args
        if _same(b, value) and not _same(a, value):
            return ast.unparse(a)
        if _same(a, value) and not _same(b, value):
            return ast.unparse(b)
    return text


def no_looser(check: Any, kv: dict[str, Any]) -> dict[str, Any] | None:
    """The plan's own ``expected`` and ``tolerance`` of ``check`` when its band lies within the band of the ordered check ``kv``
    (``|expected - ordered| + tolerance <= ordered tolerance``; a relative tolerance as the absolute one it is there): such a
    check judges every result the order does, and some it would let through, so an order never loosens it. ``None`` for any
    other check."""
    mode = str(check.get("tolerance_mode") or "absolute").strip().lower() if isinstance(check, dict) else ""
    if mode not in ("absolute", "relative"):
        return None
    expected, tolerance = _number(check.get("expected")), _number(check.get("tolerance"))
    if expected is None or tolerance is None or tolerance < 0:
        return None
    band = tolerance * abs(expected) if mode == "relative" else tolerance
    if (band > 0 or mode == "absolute") and abs(expected - float(kv["value"])) + band <= float(kv["tolerance"]) * (1 + 1e-9):
        return {"expected": check["expected"], "tolerance": check["tolerance"] if mode == "absolute" else band}
    return None


def fill_checks(design: dict[str, Any], data: dict[str, Any], source_labels: dict[str, str],
                record: dict[str, Any] | None = None) -> dict[str, Any]:
    """The plan's checks named for a known value, with FI writing their kind, expected value, tolerance and source
    from the commission: the plan's model gives only the case and the measure. A known value the plan has no check
    for gets one from FI (its name, the commission's case in words, and the same four parts), so every known value
    is checked; plan.md says which (``commission.oracle_gaps``, read before this).

    ``record``: FI's own computation of the known values (``.fi/known_values.json``). For a limit with a value of FI's
    own computation of the source's construction (:func:`construction_value`), the plan's check of it is followed by
    one more, :func:`construction_name`, at its case and on its quantity, expecting FI's value: any number past a limit
    passes the limit's check, a model other than the source's too. Written afresh on every call (one written before is
    replaced), so it is always FI's."""
    from .oracle_check import _KIND_KEYS, _REFERENCE_KEYS

    protocol = design.get("protocol") if isinstance(design, dict) else None
    if not isinstance(protocol, dict):
        return design
    by = {_fold(kv.get("name")): kv for kv in _commission.pinned(data)}  # the known values, then the ordered checks

    def fi_part(kv: dict[str, Any], measure: Any = None) -> dict[str, Any]:
        if kv.get("ordered"):  # a person's order: its number is theirs, its reason is what it follows from
            part = {"kind": "published_value", "expected": float(kv["value"]), "tolerance": float(kv["tolerance"]),
                    "tolerance_mode": "absolute", "reference": f"derivation: {kv['passage']}"}
            # An order with nothing to measure (no `measure`) names no number FI can judge it by: written without its
            # numbers, it is set aside by the gate (core/oracle_check.py ``judgeable``) and the paper says it was not run,
            # never left to the script to report as it likes. The order itself is the commission's, in the paper.
            return part if str(measure or "").strip() else {k: v for k, v in part.items() if k not in ("expected", "tolerance")}
        label = source_labels.get(str(kv["source"]["file"]))
        where = f"[{label}]" if label else f"the supplied full text {Path(str(kv['source']['file'])).name}"
        part = {"kind": "published_value", "expected": float(kv["value"]), "tolerance": float(kv["tolerance"]),
                "tolerance_mode": "absolute", "reference": f"{where}, where it states: \"{kv['passage']}\""}
        bound = _commission.bound_of(kv)
        if not bound:
            return part
        # A limit is checked as how far the quantity falls on its wrong side, expecting 0 (the form a violation takes,
        # core/oracle_forms.py): every check of a number then judges it one-sided, and the shortfall stays the number.
        # A plan that wrote the shortfall itself gives its quantity: FI writes the limit's own number, never a second wrap.
        inner = _quantity(measure, float(kv["value"]), bound, float(kv["tolerance"]))
        part["bound"] = bound
        part["reference"] += (f" (a limit: FI checks that the quantity is {bound.replace('_', ' ')} "
                              f"{float(kv['value']):g}; its number is how far it falls beyond, 0 when it does not)")
        if inner is None:  # nothing to measure the quantity by: the check names no number FI can judge
            del part["expected"]
            return part
        return {**part, "measure": wrap(inner, float(kv["value"]), bound), "expected": 0.0}

    computed = {_fold(v.get("name")): v for v in (record or {}).get("values") or [] if isinstance(v, dict)}
    own_names = {_fold(construction_name(kv.get("name"))) for kv in by.values()}
    oracles, named, added = [], set(), set()  # (one check of FI's own computation per known value)
    for o in protocol.get("oracles") if isinstance(protocol.get("oracles"), list) else []:
        if isinstance(o, str) and _fold(o) in by:  # a check written as its name alone (oracle_check.declared)
            o = {"name": o.strip(), "check": o.strip()}
        if _fold(o.get("name") if isinstance(o, dict) else o) in own_names:
            continue  # FI's check of its own computation, written again below from the record (never as a plan wrote it)
        kv = by.get(_fold(o.get("name"))) if isinstance(o, dict) else None
        if kv is not None:
            named.add(_fold(kv.get("name")))
            part = fi_part(kv, o.get("measure"))
            if kv.get("ordered") and "expected" in part:  # a check at least as hard as the order keeps its own numbers: a floor
                part = {**part, **(no_looser(o, kv) or {})}
            gone = (("expected", "measure") if _commission.bound_of(kv) and "expected" not in part
                    else ("expected", "tolerance") if kv.get("ordered") and "expected" not in part else ())
            o = {**{k: v for k, v in o.items()
                    if k not in (*_KIND_KEYS, *_REFERENCE_KEYS, "expected_formula", "bound", *gone)}, **part}
        oracles.append(o)
        found = (construction_value(computed.get(_fold(kv.get("name"))))
                 if kv is not None and _commission.bound_of(kv) and _fold(construction_name(kv["name"])) not in added
                 else None)
        if found is not None and "expected" in o:
            label = source_labels.get(str(kv["source"]["file"]))
            where = f"[{label}]" if label else f"the supplied full text {Path(str(kv['source']['file'])).name}"
            own = _construction_check(kv, o, found, where)
            if own is not None:
                oracles.append(own)
                added.add(_fold(own["name"]))
    oracles += [{"name": kv["name"], "check": f"the commission's {'ordered check' if kv.get('ordered') else 'known value'} "
                 f"for {kv['case']}", **fi_part(kv)} for key, kv in by.items() if key not in named]
    criteria = protocol.get("criteria")
    if isinstance(criteria, list) and any(_commission.bound_of(kv) for kv in by.values()):
        kept, _left_out = limit_criteria(criteria, data)
        return {**design, "protocol": {**protocol, "oracles": oracles, "criteria": kept}}
    return {**design, "protocol": {**protocol, "oracles": oracles}}


_WRITTEN_LABEL = re.compile(r"^\[(W?\d+)\], where it states")


def kept(design: Any, quest_root: Path) -> Any:
    """``design`` with the commission's part of each known value's check (kind, expected value, tolerance, direction,
    source: :func:`fill_checks`) written again from the quest's own copy of the commission (and FI's check of its own
    computation of a limit's source construction from the quest's ``.fi/known_values.json``). A revision of the plan by a
    model rewrites its checks and would otherwise keep what it wrote over the commission's numbers (a limit read as a
    value to equal); the plan as every step reads it (core/plan.py ``load_design``) always carries the commission's.
    Unchanged without a commission or a design. The source label FI wrote before (``[1], where it states``) is kept."""
    staged = _commission.staged_path(quest_root)
    if not isinstance(design, dict) or not isinstance(design.get("protocol"), dict) or not staged.is_file():
        return design
    try:
        data = _commission.read(staged)
    except _commission.CommissionRefused:
        return design
    if not _commission.pinned(data):
        return design
    names = {_fold(k.get("name")): str((k.get("source") or {}).get("file")) for k in _commission.pinned(data)}
    labels: dict[str, str] = {}
    for o in design["protocol"].get("oracles") if isinstance(design["protocol"].get("oracles"), list) else []:
        if isinstance(o, dict) and _fold(o.get("name")) in names:
            if found := _WRITTEN_LABEL.match(str(o.get("reference") or "")):
                labels[names[_fold(o.get("name"))]] = found.group(1)
    return fill_checks(design, data, labels, record_of(quest_root))


def limit_criteria(criteria: list[Any], data: dict[str, Any]) -> tuple[list[Any], list[str]]:
    """``(the criteria, the names of those left out)``: the check of a commission's limit measures how far the quantity
    falls beyond it, so a criterion on the check's value would read that shortfall as the quantity. One that says the
    limit itself (``higher`` than a floor, ``lower`` than a ceiling, at the limit) is read on the shortfall, lower is
    better, met at 0; any other bar on the quantity's value cannot be read from the check and is left out."""
    limits = {_fold(kv.get("name")): kv for kv in data.get("known_values") or [] if _commission.bound_of(kv)}
    kept: list[Any] = []
    left_out: list[str] = []
    for c in criteria:
        kv = limits.get(_fold(c.get("oracle"))) if isinstance(c, dict) and c.get("use") == "value" else None
        if kv is None:
            kept.append(c)
            continue
        same = c.get("direction") == ("higher" if _commission.bound_of(kv) == "at_least" else "lower")
        target = _number(c.get("target"))
        if same and target is not None and math.isclose(target, float(kv["value"]), rel_tol=1e-12, abs_tol=0.0):
            kept.append({**c, "use": "error", "direction": "lower", "target": 0})
        else:
            left_out.append(str(c.get("name") or c.get("oracle")))
    return kept, left_out


# A change of the plan's checks (a reader's request, a repair) may hold a commission's limit against its direction: a cap,
# a point or a band on the quantity the commission states only as "at least" (or "at most"), at that value's case. Such a
# check fails an honest value the commission does not rule out, and the code is sent back toward a wrong number. FI does
# not take it (core/engine_plan.py ``_keep_limits_direction``). An added rule over a model's reply, said plainly: it
# decides from FI's own records only (the commission, the check FI fills for it, FI's own computation of the source's
# construction), never from a number or a name that looks alike.
DIRECTION_PROBES = (0.01, 0.02, 0.05, 0.1, 0.2)  # how far past the value an honest value is probed, as a share of it
JUDGING = ("case", "measure", "expected", "expected_formula", "tolerance", "tolerance_mode",
           "bound")  # what decides a check's verdict


def _canon(x: Any) -> str:
    return json.dumps(x, sort_keys=True, default=str)


def _same_case(a: Any, b: Any) -> bool:
    """Whether two cases name the same setting as FI's judging reads them (core/oracle_check.py ``_same_setting``: 10 and
    10.0 are one value), a flag never the same as a number."""
    from .oracle_check import _same_setting

    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
        return False
    return all(isinstance(a[k], bool) == isinstance(b[k], bool) for k in a) and _same_setting(a, b)


def _readings(check: dict[str, Any], fixed: dict[str, float] | None = None) -> list[tuple[float, float]]:
    """``(expected, limit)`` for each number FI may judge ``check`` by: the one typed and, when the check has an
    ``expected_formula`` FI computes on its case, the formula's value, which FI writes over a typed number that
    disagrees with it before anything runs and puts back over one a rewrite moved off it (``Engine._apply_expected_formulas``,
    ``Engine._put_back_moved_expected``), read as they read it, with the plan's ``fixed`` settings for a name the case does
    not set. Empty when it can be judged by neither."""
    from .oracle_check import limit_of
    from .oracle_forms import formula_value

    out: list[tuple[float, float]] = []
    expected, limit, _mode = limit_of(check)
    if expected is not None and limit is not None:
        out.append((expected, limit))
    if check.get("expected_formula"):
        value, _why = formula_value(check, fixed)
        if value is not None:
            expected, limit, _mode = limit_of({**check, "expected": value})
            if expected is not None and limit is not None:
                out.append((expected, limit))
    return out


def _value_at(measure: Any, quantity: str, x: float) -> float | None:
    """What ``measure`` gives when ``quantity`` is ``x`` in every trial of the run: a ``mean()`` over the trials (and a total,
    whose number of trials cancels) is what it takes of one trial, an ``sd()`` 0 (core/oracle_forms.py ``across_form``); ``None`` when it cannot be computed from
    the quantity alone."""
    from .oracle_forms import across_form, evaluate

    text = str(measure or "")
    form = across_form(text)
    values: dict[str, Any] = {quantity: x}
    if form is not None:
        for alias, (operator, inner) in form.aliases.items():
            one = evaluate(inner, {quantity: x}).value if operator != "sd" else 0.0
            if not isinstance(one, (int, float)):
                return None
            values[alias] = one
        text = form.text
    got = evaluate(text, values).value
    return float(got) if isinstance(got, (int, float)) else None


def _fails(check: dict[str, Any], quantity: str, x: float, fixed: dict[str, float] | None = None) -> bool | None:
    """Whether ``check`` fails when its quantity is ``x`` (in every trial, :func:`_value_at`), as FI judges it
    (core/oracle_check.py ``judged``) by any of the numbers it may be judged by (:func:`_readings`); ``None`` when its
    number cannot be computed from the quantity alone or it cannot be judged."""
    got = _value_at(check.get("measure"), quantity, x)
    readings = _readings(check, fixed)
    if got is None or not readings:
        return None
    return any(abs(got - expected) > limit for expected, limit in readings)


def _over_trials(quantity: str | None) -> str | None:
    """``q`` for a quantity written ``mean(q)`` (the commission check judged over the trials of a run), else as given."""
    try:
        body = ast.parse(str(quantity), mode="eval").body if quantity else None
    except (SyntaxError, ValueError):
        return quantity
    if (isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == "mean" and len(body.args) == 1
            and not body.keywords and isinstance(body.args[0], ast.Name)):
        return body.args[0].id
    return quantity


def _links(checks: list[dict[str, Any]], data: dict[str, Any]) -> list[dict[str, Any]]:
    """Each commission value given as a limit whose commission-named check, as FI fills it, has a case and a measure of
    one quantity: ``{"kv", "bound", "value", "scale", "quantity", "case"}``. A bare or absent check links nothing."""
    from .oracle_forms import is_name

    by = {_fold(o.get("name")): o for o in checks}
    out: list[dict[str, Any]] = []
    for kv in data.get("known_values") or []:
        bound = _commission.bound_of(kv)
        check = by.get(_fold(kv.get("name"))) if bound else None
        value = _number(kv.get("value")) if bound else None
        if check is None or value is None or not isinstance(check.get("case"), dict) or not check["case"]:
            continue
        quantity = _over_trials(_quantity(check.get("measure"), value, bound)) if check.get("measure") else None
        if not quantity or not is_name(quantity):
            continue
        tolerance = abs(_number(kv.get("tolerance")) or 0.0)
        out.append({"kv": str(kv["name"]), "bound": bound, "value": value, "quantity": quantity.strip(),
                    "scale": abs(value) if value != 0 else (10 * tolerance or 1e-9), "case": dict(check["case"])})
    return out


def _honest(x: float, link: dict[str, Any], links: list[dict[str, Any]]) -> bool:
    """Whether ``x`` meets every other commission value on the same quantity at the same case, each by its stated value."""
    for other in links:
        if other is link or other["quantity"] != link["quantity"] or not _same_case(other["case"], link["case"]):
            continue
        if (other["bound"] == "at_least" and x < other["value"]) or (other["bound"] == "at_most" and x > other["value"]):
            return False
    return True


def _against(check: dict[str, Any], earlier: dict[str, Any] | None, link: dict[str, Any], links: list[dict[str, Any]],
             own: float | None, fixed: tuple[dict[str, float], dict[str, float]] = ({}, {})) -> float | None:
    """The honest value of the link's quantity that ``check`` fails and its earlier version passed, or ``None``
    (``fixed``: the plan's fixed settings after and before the change, for a formula, :func:`_readings`)."""
    from .oracle_forms import names

    measure = str(check.get("measure") or "").strip()
    if not _same_case(check.get("case"), link["case"]) or not measure or set(names(measure, across=True)) != {link["quantity"]}:
        return None
    if not _readings(check, fixed[0]):
        return None
    if earlier is not None and not _same_case(earlier.get("case"), link["case"]):
        earlier = None  # an earlier version at another case held nothing at this one
    sign = 1.0 if link["bound"] == "at_least" else -1.0
    for share in DIRECTION_PROBES:
        x = link["value"] + sign * share * link["scale"]
        if not _honest(x, link, links):
            continue
        failed = _fails(check, link["quantity"], x, fixed[0])
        if failed is None:
            return None
        if failed and not (earlier is not None and _fails(earlier, link["quantity"], x, fixed[1])):
            # FI's own computation of the source's construction decides the quantity's value, not the reply: a check
            # that value passes is taken.
            if own is not None and _fails(check, link["quantity"], own, fixed[0]) is False:
                return None
            return x
    return None


def against_direction(before: Any, after: Any, data: dict[str, Any],
                      record: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """The checks a change of the plan added or changed (``before`` -> ``after``, both designs as FI loads them: core/plan.py
    ``load_design``, :func:`kept`; a limit's commission-named check too, by its own value only) that hold a commission value given as a limit against its direction, by folded name:
    ``{"check", "known_value", "quantity", "bound", "value", "probe", "earlier"}``. Such a check measures exactly the
    quantity of the commission-named check, at its case (as FI loads the plan before or after the change), and fails a
    value ``probe`` a little past the limit on its allowed side that meets every commission value stated there, which
    its earlier version (``earlier``, or ``None`` for a new check) passed, and which FI's own computation of the source's
    construction (``record``), when FI has one, does not stand against. Empty without such a link."""
    from .oracle_check import declared

    def checks(design: Any) -> list[dict[str, Any]]:
        protocol = design.get("protocol") if isinstance(design, dict) else None
        return declared(protocol if isinstance(protocol, dict) else None)

    old, new = checks(before), checks(after)
    links = _links(old, data)
    # (one link per known value, case and quantity: a rewrite that measures the commission check by another name links
    # that name too)
    links += [k for k in _links(new, data)
              if not any(k["kv"] == b["kv"] and _same_case(k["case"], b["case"]) and k["quantity"] == b["quantity"] for b in links)]
    if not links:
        return {}
    kvs = [kv for kv in data.get("known_values") or [] if isinstance(kv, dict)]
    # FI writes its own construction check, and a value to equal is a point the commission states itself: neither is
    # judged. A limit's commission-named check is judged too, by its own value's links only: a change may give it a
    # measure that FI's fill then holds to the limit against its direction.
    skip = ({_fold(construction_name(kv.get("name"))) for kv in kvs}
            | {_fold(kv.get("name")) for kv in kvs if not _commission.bound_of(kv)})
    own_value = {_fold(kv.get("name")): str(kv.get("name")) for kv in kvs if _commission.bound_of(kv)}
    computed = {_fold(v.get("name")): v for v in (record or {}).get("values") or [] if isinstance(v, dict)}
    own = {link["kv"]: (construction_value(computed.get(_fold(link["kv"]))) or {}).get("value") for link in links}
    earlier = {_fold(o["name"]): o for o in old}
    from .oracle_forms import fixed_settings_of_design

    fixed = (fixed_settings_of_design(after) if isinstance(after, dict) else {},
             fixed_settings_of_design(before) if isinstance(before, dict) else {})
    out: dict[str, dict[str, Any]] = {}
    for check in new:
        key = _fold(check["name"])
        was = earlier.get(key)
        if key in skip or key in out or (was is not None and all(_canon(was.get(k)) == _canon(check.get(k)) for k in JUDGING)):
            continue
        for link in links:
            if key in own_value and link["kv"] != own_value[key]:
                continue
            x = _against(check, was, link, links, _number(own.get(link["kv"])), fixed)
            if x is not None:
                out[key] = {"check": str(check["name"]).strip(), "known_value": link["kv"], "quantity": link["quantity"],
                            "bound": link["bound"], "value": link["value"], "probe": x, "earlier": was}
                break
    return out


def direction_note(entry: dict[str, Any], kept_earlier: bool, criteria: list[tuple[str, bool]]) -> str:
    """The sentence plan.md and run.log carry for a check :func:`against_direction` found (``criteria``: each criterion
    of the change that read it, and whether the plan's own criterion of that name was kept in its place)."""
    q = entry["quantity"]
    said = [f"FI did not take the check {entry['check']!r} from the plan's change: it holds {q} at the case of the "
            f"commission's known value {entry['known_value']!r}, which the commission states only as "
            f"{entry['bound'].replace('_', ' ')} {entry['value']:g}, and it would fail {q} = {entry['probe']:.6g}, a value "
            "the commission does not rule out.",
            "The earlier version is kept." if kept_earlier else "It was not added."]
    said += [f"The criterion {name!r} that read it was not taken from the change"
             + ("; the plan's own criterion of that name is kept as it was." if kept else ".") for name, kept in criteria]
    return " ".join(said)


def _one_quantity(measure: Any, kv: dict[str, Any]) -> bool:
    """Whether ``measure`` measures the limit ``kv``'s quantity alone, read as :func:`_quantity` reads it (FI's wrap or a
    shortfall the plan wrote itself taken off): one name, no number of its own."""
    from .oracle_forms import names

    value = _number(kv.get("value"))
    inner = (_quantity(measure, value, _commission.bound_of(kv), _number(kv.get("tolerance")) or 0.0)
             if value is not None and measure else None)
    if not inner:
        return False
    try:
        tree = ast.parse(inner, mode="eval")
    except (SyntaxError, ValueError):
        return False
    numbers = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
               and not isinstance(n.value, bool)]
    return len(names(inner, across=True)) == 1 and not numbers


def _fails_at_its_value(check: Any, kv: dict[str, Any]) -> bool:
    """Whether the plan's check of ``kv``, a value to equal (no bound), measures a shortfall at the value (``max(0, v -
    (q))`` or its mirror, a ``mean()`` over the trials read as one trial, :func:`already_beyond`) that FI's fill then holds
    to the value: it gives 0 there, more than the tolerance away, so it fails every value, an honest one too."""
    value, tolerance = _number(kv.get("value")), _number(kv.get("tolerance"))
    measure = check.get("measure") if isinstance(check, dict) else None
    if _commission.bound_of(kv) or value is None or tolerance is None or abs(value) <= abs(tolerance) or not measure:
        return False
    try:
        tree = ast.parse(str(measure), mode="eval")
    except (SyntaxError, ValueError):
        return False

    class OneTrial(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:  # noqa: N802
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "mean" and len(node.args) == 1 and not node.keywords:
                return node.args[0]
            return node

    inner = ast.unparse(ast.fix_missing_locations(OneTrial().visit(tree)))
    return any(already_beyond(inner, value, side, tolerance) for side in ("at_least", "at_most"))


def keep_by_name(before: list[Any], reply: list[Any], data: dict[str, Any]) -> tuple[list[Any], list[str]]:
    """``(the checks, the commission-named ones put back whole)``: a rewrite of the plan's checks keeps every check named
    for a commission value in ``before``, by its name. The reply may change only its ``case`` and its ``measure`` (a
    limit's measure only to its quantity alone, :func:`_one_quantity`; else the earlier measure stays): FI writes the
    rest from the commission. One the reply dropped comes back as it was. Without a commission value, ``reply``; a
    check of a value to equal that fails at that value (:func:`_fails_at_its_value`) is the reply's, as it came."""
    import copy

    def key(o: Any) -> str:
        return _fold(o.get("name") if isinstance(o, dict) else o)

    named = {_fold(kv.get("name")): kv for kv in _commission.pinned(data)}
    kept = {key(o): o for o in before if key(o) in named and not _fails_at_its_value(o, named[key(o)])}
    if not kept:
        return list(reply), []
    out: list[Any] = []
    for o in reply:
        k = key(o)
        if k not in kept:
            out.append(o)
            continue
        b = kept[k]
        merged = copy.deepcopy(b) if isinstance(b, dict) else {"name": str(b).strip(), "check": str(b).strip()}
        if isinstance(o, dict):
            if "case" in o:
                merged["case"] = o["case"]
            if "measure" in o and (not _commission.bound_of(named[k]) or _one_quantity(o.get("measure"), named[k])):
                merged["measure"] = o["measure"]
        out.append(merged if merged != b else b)
    seen = {key(o) for o in reply}
    back = [b for k, b in kept.items() if k not in seen]
    return out + [copy.deepcopy(b) for b in back], [str(b.get("name") if isinstance(b, dict) else b).strip() for b in back]
