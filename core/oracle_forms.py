"""How a check against a known answer (an oracle, :mod:`core.oracle_check`) is written, so that the plan and the
simulation cannot mean two different numbers by it.

Two live quests failed on the same kind of mistake. A power-conservation check expected 1 (the ratio of output to input)
while the simulation measured 0 (the violation): the same physics in two representations, and the repair blamed the
check. A second quest expected a truncated 0.367879 within 1e-12, and step-size limits as the answers at a finite step.
The rule that an invariant's value is its worst violation, expected 0, existed only in a prompt. This module is where the
engine holds it:

* **One numeric form per kind.** :data:`VIOLATION_KINDS` (a conserved quantity or other invariant, a symmetry or
  scaling law, an independent second implementation): the number is the worst absolute (or declared relative)
  violation and the expected value is 0. :data:`QUANTITY_KINDS` (a special or limiting case, a published benchmark
  value, a convergence rate): the number is the quantity itself, with its expected value and tolerance.
  :func:`enforce` rewrites a check that does not fit when the rewrite cannot change its verdict (a violation-kind check
  whose number is a formula and whose expected value is not 0 becomes ``abs((formula) - expected)`` expecting 0), and
  otherwise returns a precise request for the plan.
* **How the number is computed** is part of the protocol: an oracle's ``measure`` is a formula of the names the
  simulation's ``run_cell``/``run_trial`` returns (``abs(P_out - P_in) / P_in``), in the small language of
  :func:`evaluate` (numbers, the returned names, ``+ - * / ** %``, and the functions in :data:`FUNCTIONS`), parsed with
  :mod:`ast` and never run as code. A ``measure`` that is one returned name is the formula of that name, so every
  oracle written before this keeps working. The engine applies the formula to what the simulation returned on the
  oracle's case (:func:`core.trial_runner.measure_oracles`): the script never decides the representation.
* **A test run of the checks before the study** (:func:`mismatch`): the oracle gate's first measurement, before the
  protocol is frozen, is read for a number whose size says the plan and the simulation mean different things by the
  check (a conservation check expecting 1 that measures about 0, a value orders of magnitude from its expected one), so
  the plan is asked once to look at the definition before any repair of the script is spent on it.
"""

from __future__ import annotations

import ast
import keyword
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from statistics import NormalDist, fmean
from typing import Any, Callable

from . import oracle_check as _oracle

#: The kinds whose number is the worst violation of a rule, expected to be 0.
VIOLATION_KINDS = ("invariant", "symmetry", "second_implementation")
#: The violation kinds whose 0 holds by mathematics (a conserved quantity's drift, a symmetry's violation). A second
#: implementation's 0 holds only when both computations compute the same quantity: that is the plan's claim, which FI's
#: referee may dispute (core/oracle_challenge.py::zero_by_form).
RULE_KINDS = ("invariant", "symmetry")
#: The kinds whose number is the quantity itself, compared with a known value.
QUANTITY_KINDS = ("special_case", "published_value", "convergence_rate")

MAX_FORMULA_CHARS = 400
_MAX_NODES = 150


def _variadic(fn: Callable[..., float]) -> Callable[..., float]:
    def call(*args: float) -> float:
        if not args:
            raise ValueError("it is given nothing")
        return float(fn(args))
    return call


def _round(x: float, digits: float = 0) -> float:
    return float(round(x, int(digits)))


#: The functions a formula may call, and nothing else.
FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs, "min": _variadic(min), "max": _variadic(max), "sum": _variadic(math.fsum),
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "atan2": math.atan2, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh, "hypot": math.hypot,
    "floor": math.floor, "ceil": math.ceil, "round": _round,
}
#: The names a formula may use that are not returned by the simulation.
CONSTANTS: dict[str, float] = {"pi": math.pi}
#: The functions that take any number of numbers: a name the simulation returns as one number per value each run
#: compares (core/in_run.py) is given to them as all those numbers (``max(k_hat) / min(k_hat)``), and is read nowhere else.
SPREAD_OVER = frozenset({"min", "max", "sum"})
#: What a check's ``measure`` may take over the trials of its case, which FI works out once on the trials together (never on
#: one run): ``mean(x)`` and ``sd(x)`` (the sample standard deviation) of a number or formula ``x`` each trial returns. So is
#: ``sum(x)``, the total, where the totals cancel (:func:`_totals`: ``sum(a * hit) / sum(hit)``).
ACROSS_TRIALS = ("mean", "sd")


def _ellipk(m: float) -> float:
    """The complete elliptic integral of the first kind in SciPy's convention, ``scipy.special.ellipk(m)`` with the
    parameter ``m = k**2``: ``pi / (2 * AGM(1, sqrt(1 - m)))`` (no SciPy needed)."""
    if not m < 1:
        raise ValueError("ellipk(m) needs m < 1")
    a, b = 1.0, math.sqrt(1.0 - m)
    for _ in range(64):
        if abs(a - b) <= 1e-16 * a:
            break
        a, b = (a + b) / 2, math.sqrt(a * b)
    return math.pi / (2 * a)


def _bessel(n: int) -> Callable[[float], float]:
    """The Bessel function of the first kind ``J_n`` (SciPy's ``scipy.special.j0``/``j1``, not the spherical ones):
    ``(1/2pi) * integral over a full period of cos(n*t - x*sin(t))``, by the trapezoid rule, which is exact to rounding
    for a smooth periodic integrand once there are more points than ``|x|`` (here ``4|x| + 64``; no SciPy needed)."""
    def j(x: float) -> float:
        if abs(x) > 1e4:
            raise ValueError(f"j{n}(x) is computed here for |x| <= 1e4")
        points = int(4 * abs(x)) + 64
        return math.fsum(math.cos(n * t - x * math.sin(t))
                         for t in (2 * math.pi * k / points for k in range(points))) / points
    return j


_STANDARD_NORMAL = NormalDist()


def _ndtr(x: float) -> float:
    """The standard normal distribution function, SciPy's ``scipy.special.ndtr(x)`` = P(Z <= x)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _ndtri(p: float) -> float:
    """The inverse of :func:`_ndtr`, SciPy's ``scipy.special.ndtri(p)``: the x with P(Z <= x) = p, for 0 < p < 1."""
    if not 0.0 < p < 1.0:
        raise ValueError("ndtri(p) needs 0 < p < 1")
    return _STANDARD_NORMAL.inv_cdf(p)


def _erfinv(y: float) -> float:
    """The inverse error function, SciPy's ``scipy.special.erfinv(y)``, for -1 < y < 1. Odd by construction, and worked
    out from the tail ``(1 - |y|) / 2``, which is exact in floats (``(y + 1) / 2`` near y = 1 is not)."""
    if not -1.0 < y < 1.0:
        raise ValueError("erfinv(y) needs -1 < y < 1")
    if y == 0.0:
        return 0.0
    return math.copysign(-_ndtri((1.0 - abs(y)) / 2.0) / math.sqrt(2.0), y)


#: Functions only FI's own working-out of a derivation may use (core/oracle_triage.py::calculate), never a check's
#: formula: a plan writes its expected value with them, a simulation's returned names are never passed through them.
#: General mathematics, no field's own formulas.
SPECIAL_FUNCTIONS: dict[str, Callable[..., float]] = {
    "ellipk": _ellipk, "erf": math.erf, "erfc": math.erfc, "gamma": math.gamma, "lgamma": math.lgamma,
    "j0": _bessel(0), "j1": _bessel(1), "J0": _bessel(0), "J1": _bessel(1),
    "ndtr": _ndtr, "ndtri": _ndtri, "erfinv": _erfinv,
}
#: The special functions a working written in prose (a check's derivation, a paper's formula) is worked out with. Only
#: ``expected_formula`` is written in a language FI states (:data:`EXPECTED_FORMULA_LANGUAGE`); in prose ``gamma(T)`` or
#: ``j0(x)`` can be the author's own function, so the others are never read there.
PROSE_FUNCTIONS: dict[str, Callable[..., float]] = {"ellipk": _ellipk}
#: The functions FI's own analysis of a study (core/analysis_frame.py) may call besides :data:`FUNCTIONS` and
#: :data:`SPECIAL_FUNCTIONS`: a plain word a plan writes for the mean of numbers. Never a check's formula, whose language
#: (:data:`FUNCTION_LIST`) stays as it is.
ANALYSIS_FUNCTIONS: dict[str, Callable[..., float]] = {"mean": _variadic(fmean)}
#: What an analysis formula may call beyond :data:`FUNCTIONS` (``evaluate(..., special=ANALYSIS_SPECIAL)``).
ANALYSIS_SPECIAL: dict[str, Callable[..., float]] = {**SPECIAL_FUNCTIONS, **ANALYSIS_FUNCTIONS}
#: The words for a summary of numbers, and what it is of one number.
_SUMMARIES = {"min": ("minimum", "that number"), "max": ("maximum", "that number"), "sum": ("sum", "that number"),
              "mean": ("mean", "that number"), "avg": ("mean", "that number"), "average": ("mean", "that number"),
              "median": ("median", "that number"), "std": ("standard deviation", "zero"),
              "stdev": ("standard deviation", "zero"), "var": ("variance", "zero"), "variance": ("variance", "zero"),
              "range": ("range", "zero"), "ptp": ("range", "zero"), "count": ("count", "one")}

_BINARY: dict[type, Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
    # math.pow, not **: a negative base to a fractional power is an error here, never a complex number.
    ast.Div: lambda a, b: a / b, ast.Pow: math.pow, ast.Mod: lambda a, b: a % b,
}
_UNARY: dict[type, Callable[[float], float]] = {ast.USub: lambda a: -a, ast.UAdd: lambda a: +a}
_WHAT: dict[type, str] = {
    ast.Attribute: "a dot (an attribute such as x.y)", ast.Subscript: "an index (such as x[0])",
    ast.Compare: "a comparison", ast.BoolOp: "and/or", ast.IfExp: "if/else", ast.Lambda: "a lambda",
    ast.List: "a list", ast.Tuple: "a tuple", ast.Dict: "a mapping", ast.Set: "a set",
    ast.ListComp: "a comprehension", ast.GeneratorExp: "a comprehension", ast.Starred: "a *",
    ast.NamedExpr: "an assignment",
}

FUNCTION_LIST = ", ".join(sorted(FUNCTIONS))
#: How a formula may be written, for the sentences a person and the plan read.
LANGUAGE = (
    "numbers, the names the simulation function returns, + - * / ** %, parentheses and the functions "
    f"{FUNCTION_LIST} (and the constant pi); on fixed numbers only, also {', '.join(sorted(SPECIAL_FUNCTIONS))} (such as "
    "`ndtri(0.975)`); over the trials of the case, `mean(x)` or `sd(x)` of a name each trial returns, or a ratio of two "
    "totals, `sum(x) / sum(y)`"
)


def formula_problem(text: Any) -> str:
    """Why FI's evaluator would refuse ``text`` as a formula (the very test it applies: length, nodes, what it may call),
    or ``""`` when it would read it."""
    return _tree(text)[1]


def _on_fixed_numbers(call: ast.Call) -> bool:
    """Whether a call takes no name a simulation returns: its arguments hold only numbers and calls. Not ``pi`` either: a
    simulation that returns a value named ``pi`` gives that name its value (:func:`evaluate`)."""
    inner = {id(c.func) for a in call.args for c in ast.walk(a) if isinstance(c, ast.Call)}
    return all(not isinstance(n, ast.Name) or id(n) in inner for a in call.args for n in ast.walk(a))


def _tree(text: Any, functions: dict[str, Callable[..., float]] | None = None,
          across: bool = False, *, fixed_special: bool | None = None) -> tuple[ast.Expression | None, str]:
    """The parsed formula, or ``(None, why it cannot be read)``. ``functions``: the functions it may call (default
    :data:`FUNCTIONS`). ``across``: it is a check's measure, which may also call mean() and sd() (:data:`ACROSS_TRIALS`);
    no other reader accepts them. ``fixed_special``: a special function (:data:`SPECIAL_FUNCTIONS`) may also be called on
    fixed numbers (``ndtri(0.975)``), a number FI computes itself; never on a name the simulation returns. A plan's check
    that did so could not be read, and its two tests of an equation were counted against the code. By default only the
    plain reader (no ``functions`` given) allows it: a reader given its own functions keeps to them."""
    if fixed_special is None:
        fixed_special = functions is None
    if functions is None:
        functions = {**FUNCTIONS, **dict.fromkeys(ACROSS_TRIALS)} if across else FUNCTIONS
    text = str(text if text is not None else "").strip()
    if not text:
        return None, "it is empty"
    if len(text) > MAX_FORMULA_CHARS:
        return None, f"it is longer than {MAX_FORMULA_CHARS} characters"
    if re.search(r"[\n\r#\x00]", text):
        return None, "it runs over more than one line or holds a comment"
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        return None, f"it is not a formula ({e.msg})"
    except (ValueError, RecursionError, MemoryError):
        return None, "it is not a formula"
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_NODES:
        return None, "it is too long a formula"
    calls = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
    call_of = {id(n.func): n for n in nodes if isinstance(n, ast.Call)}
    for node in nodes:
        if isinstance(node, (ast.Expression, ast.Load)) or type(node) in _BINARY or type(node) in _UNARY:
            continue
        if isinstance(node, (ast.BinOp, ast.UnaryOp)):
            op = node.op
            if type(op) not in _BINARY and type(op) not in _UNARY:
                return None, f"it uses the operator {type(op).__name__}, which a formula here may not"
            continue
        if isinstance(node, ast.Name):
            if id(node) in calls and node.id not in functions and not (
                    fixed_special and node.id in SPECIAL_FUNCTIONS and _on_fixed_numbers(call_of[id(node)])):
                return None, f"it calls {node.id}(), which is not one of {FUNCTION_LIST}"
            # A special function's name not called is a setting of that name (a damping rate `gamma`, a current `j0`).
            if id(node) not in calls and node.id in FUNCTIONS:
                return None, f"it uses the function {node.id} without calling it"
            continue
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                return None, f"it holds {node.value!r}, which is not a number"
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                return None, "it calls something that is not one of the functions a formula may use"
            if node.keywords:
                return None, f"it calls {node.func.id}() with a named argument"
            continue
        return None, f"it uses {_WHAT.get(type(node), type(node).__name__)}, which a formula here may not"
    return tree, ""


def one_number_summary(text: Any) -> str:
    """Why ``text``, a formula FI's own analysis works out, says nothing as written: it summarises one number, as
    ``max(growth)`` does. The analysis gives each name one number at a setting (that setting's mean of a result, the
    setting's own value, a fixed value), so a maximum of it is that number and ``max(growth) - min(growth)`` is 0 at every
    setting. ``""`` when it summarises nothing of one number. A plain sentence, for the plan's model and a person."""
    try:
        tree = ast.parse(str(text if text is not None else "").strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ""
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SUMMARIES
                and len(node.args) == 1 and not node.keywords and not isinstance(node.args[0], ast.Starred)):
            continue
        word, value = _SUMMARIES[node.func.id]
        called = {id(n.func) for n in ast.walk(node.args[0]) if isinstance(n, ast.Call)}
        named = any(isinstance(n, ast.Name) and id(n) not in called and n.id not in CONSTANTS for n in ast.walk(node.args[0]))
        return (f"`{ast.unparse(node)}` is a {word} over one number{' per setting' if named else ''}, which is {value}; "
                "say whether it is over the trials of a setting or over the settings")
    return ""


def problem(text: Any) -> str | None:
    """Why ``text`` cannot be read as a check's measure (a formula that may take mean() and sd() over the trials), or
    ``None`` when it can."""
    tree, why = _tree(text, across=True)
    if tree is None:
        return why
    return across_problem(text) or None


def names(text: Any, functions: dict[str, Callable[..., float]] | None = None, *, across: bool = False) -> list[str]:
    """The names a formula takes from what the simulation returns (not its functions or constants), in order; empty
    when it cannot be read (with ``functions``, the functions it may call, as :func:`evaluate` reads it; ``across``: a
    check's measure, whose mean() and sd() hold names too)."""
    tree, _ = _tree(text, functions, across)
    if tree is None:
        return []
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    found = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in calls and n.id not in CONSTANTS]
    found.sort(key=lambda n: (n.lineno, n.col_offset))  # as written, left to right
    return list(dict.fromkeys(n.id for n in found))


def _totals(node: ast.AST, found: list[ast.Call]) -> float | None:
    """The power of the number of trials ``node`` grows with when each ``sum(x)`` of one number in it is the total of ``x``
    over the trials: 1 for ``sum(x)``, 0 for ``sum(x) / (n * sum(y))``, ``None`` when it is no single power (``sum(x) - 1``).
    ``found`` collects those calls; none inside a mean() or sd(), which is taken over the trials itself."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ACROSS_TRIALS:
        return 0
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sum" and len(node.args) == 1:
        found.append(node)
        return 1
    if isinstance(node, ast.UnaryOp):
        return _totals(node.operand, found)
    if isinstance(node, ast.BinOp):
        a, b = _totals(node.left, found), _totals(node.right, found)
        if a is None or b is None:
            return None
        if isinstance(node.op, (ast.Mult, ast.Div)):
            return a + b if isinstance(node.op, ast.Mult) else a - b
        if isinstance(node.op, ast.Pow):
            power = node.right.value if isinstance(node.right, ast.Constant) else None
            return 0 if a == b == 0 else a * power if isinstance(power, (int, float)) else None
        return a if a == b else None
    if isinstance(node, ast.Call):
        inside = {_totals(a, found) for a in node.args}
        name = node.func.id if isinstance(node.func, ast.Name) else ""
        same = inside.pop() if len(inside) == 1 else None
        return same if same == 0 or name in ("abs", "min", "max", "sum") else same / 2 if name == "sqrt" and same else None
    return 0


def _ratios(node: ast.AST) -> list[list[ast.Call]]:
    """The totals of ``node`` that belong together: those of each smallest part in which the number of trials cancels, so
    ``sum(a) / sum(b) - sum(c) / sum(d)`` has two groups. A trial counts in all the totals of one or in none."""
    found: list[ast.Call] = []
    _totals(node, found)
    parts = list(ast.iter_child_nodes(node))
    if not found or any(_totals(p, []) != 0 for p in parts):
        return [found] if found else []
    return [group for p in parts for group in _ratios(p)]


def _expression(text: Any) -> ast.AST | None:
    try:
        return ast.parse(str(text if text is not None else "").strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def growing_total(text: Any) -> str:
    """The first ``sum(x)`` of one number in a measure whose totals do not cancel, as written, or ``""``: over the trials it
    would grow with how many FI runs, so no known answer fits it, and in one trial it is ``x`` itself."""
    found: list[ast.Call] = []
    body = _expression(text)
    return ast.unparse(found[0]) if body is not None and _totals(body, found) != 0 and found else ""


def across_calls(text: Any) -> list[ast.Call]:
    """The calls a check's measure takes over the trials: each ``mean()`` and ``sd()``, outermost first, and each ``sum()`` of
    one number when the number of trials cancels out of the measure (:func:`_totals`), so a ratio of two totals is worked out
    on the trials together and never as a ratio in each trial, which a trial without the event has none of. Empty when it
    makes none or cannot be parsed."""
    body, sums = _expression(text), []
    if body is None:
        return []
    cancels = _totals(body, sums) == 0
    return [n for n in ast.walk(body) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id in ACROSS_TRIALS] + (sums if cancels else [])


def across_problem(text: Any) -> str:
    """Why what a measure takes over the trials (:func:`across_calls`) cannot be worked out, or ``""``: each takes ONE
    argument, a number or formula of names the simulation returns in one run (never another mean() or sd())."""
    for call in across_calls(text):
        shown = ast.unparse(call)
        if len(call.args) != 1 or call.keywords or isinstance(call.args[0], ast.Starred):
            return f"`{shown}` must take exactly one number or formula, the value of each trial"
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ACROSS_TRIALS
               for n in ast.walk(call.args[0])):
            return f"`{shown}` holds another mean() or sd(): each is taken over the trials once"
        inner = ast.unparse(call.args[0])
        why = _tree(inner)[1]  # the value of each trial: a measure, read as one
        if why:
            return f"the value of each trial in `{shown}` cannot be read ({why})"
        if not names(inner):
            return f"`{shown}` takes nothing the simulation returns"
    return ""


@dataclass
class AcrossForm:
    """A measure with what it takes over the trials (:func:`across_calls`) replaced by names (:func:`across_form`): ``text``
    is the measure over those names and ``aliases`` maps each to ``(operator, the formula of one trial it is taken of)``.
    ``ratios``: the names of the totals that belong together (:func:`_ratios`)."""
    text: str
    aliases: dict[str, tuple[str, str]]
    ratios: list[list[str]] = field(default_factory=list)

    def rewrite(self, other: str) -> str:
        """``other`` (a part of the same measure) with its calls replaced by the same names."""
        return _across_rewrite(other, self.aliases, {op for op, _arg in self.aliases.values()})[0]


def _across_rewrite(text: str, aliases: dict[str, tuple[str, str]],
                    operators: set[str]) -> tuple[str, dict[str, tuple[str, str]]]:
    by_key = {v: k for k, v in aliases.items()}

    class Swap(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:  # noqa: N802
            if isinstance(node.func, ast.Name) and node.func.id in operators and len(node.args) == 1:
                key = (node.func.id, ast.unparse(node.args[0]))
                if key not in by_key:
                    by_key[key] = f"__{key[0]}_{len(by_key)}__"
                    aliases[by_key[key]] = key
                return ast.copy_location(ast.Name(id=by_key[key], ctx=ast.Load()), node)
            return self.generic_visit(node)

    tree = Swap().visit(ast.parse(text.strip(), mode="eval"))
    return ast.unparse(ast.fix_missing_locations(tree)), aliases


def across_form(text: Any) -> AcrossForm | None:
    """The measure ``text`` as an :class:`AcrossForm` when it takes something over the trials (:func:`across_calls`) and
    reads without a problem; ``None`` otherwise."""
    text = str(text if text is not None else "").strip()
    if not (calls := across_calls(text)) or problem(text) is not None:
        return None
    rewritten, aliases = _across_rewrite(text, {}, {c.func.id for c in calls})  # type: ignore[attr-defined]
    name = {taken: alias for alias, taken in aliases.items()}
    ratios: list[list[str]] = []
    for group in _ratios(_expression(text)) if any(op == "sum" for op, _arg in aliases.values()) else []:
        own = [name["sum", ast.unparse(c.args[0])] for c in group]
        shared = [r for r in ratios if set(r) & set(own)]  # one total in two ratios is over the same trials in both
        ratios = [r for r in ratios if r not in shared] + [list(dict.fromkeys(sum(shared, []) + own))]
    return AcrossForm(text=rewritten, aliases=aliases, ratios=ratios)


def read_names(measure: Any) -> list[str]:
    """The names a check's ``measure`` may be read from, in the order FI's readers try them: the measure itself, as ONE returned
    name (``trial_runner._check_from`` and ``mc_error.measure_names`` take it verbatim first, so a measure written as plain
    words, ``error rate``, or with a hyphen, ``p-value``, is a name too), then the names of the formula it is."""
    text = str(measure or "").strip()
    return list(dict.fromkeys([text, *names(text, across=True)])) if text else []


def unreadable_measure(oracle: Any) -> str | None:
    """Why FI cannot compute a check's number from its own `measure`, or ``None``: the check has a case FI runs, its
    measure is written as a formula (it has an operator or a bracket, so it is not a name the simulation returns) and that
    formula cannot be read. Decided from the plan alone, before anything runs: the plan step asks the plan's model about
    such a check (:func:`enforce`), and a run never counts it against the code (``core.oracle_check.computable``). A
    measure in plain words, or one returned name, is not this: it is read as a name the simulation must return."""
    if not isinstance(oracle, dict) or not isinstance(oracle.get("case"), dict):
        return None
    raw = oracle.get("measure")
    measure = raw.strip() if isinstance(raw, str) else ""
    if not measure or is_name(measure) or not re.search(r"[()+\-*/%]", measure):
        return None
    return problem(measure)


def takes_whole_lists(text: Any) -> bool:
    """Whether ``text`` gives a returned name to min(), max() or sum() as it is (``max(k_hat)``), which takes all the numbers
    of a run that returns one per value it compares (:data:`SPREAD_OVER`)."""
    tree = _expression(text)
    return tree is not None and any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in SPREAD_OVER
        and any(isinstance(a, ast.Name) for a in n.args) for n in ast.walk(tree))


def is_name(text: Any) -> bool:
    """Whether ``text`` is one returned name alone (the form every oracle had before formulas)."""
    tree, _ = _tree(text)
    return tree is not None and isinstance(tree.body, ast.Name)


@dataclass
class Evaluated:
    """What a formula gave on one set of returned values: ``value`` (finite), or why not."""
    value: float | None = None
    unreadable: str = ""
    missing: list[str] = field(default_factory=list)
    problem: str = ""


def evaluate(text: Any, values: dict[str, Any], *,
             special: bool | dict[str, Callable[..., float]] = False) -> Evaluated:
    """``text`` computed from ``values`` (what the simulation returned). Never runs code: the parsed tree is walked
    here, and each constant is a float, so no exponent can grow an integer without bound. ``special``: FI's own
    working-out of an expected value, which may also call :data:`SPECIAL_FUNCTIONS` (``True``) or the ones given."""
    extra = special if isinstance(special, dict) else SPECIAL_FUNCTIONS if special else {}
    functions = {**FUNCTIONS, **extra}
    # A reader given its own functions (prose) keeps to them; the plain reader may call a special function on fixed numbers.
    tree, why = _tree(text, functions, fixed_special=not special)
    if tree is None:
        if across_calls(text):
            return Evaluated(unreadable="it takes mean() or sd() over trials, which have no value on one run")
        return Evaluated(unreadable=why)
    def number(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def per_value(v: Any) -> bool:
        return isinstance(v, list) and bool(v) and all(number(x) for x in v)

    missing = [n for n in names(text, functions) if not number(values.get(n)) and not per_value(values.get(n))]
    if missing:
        return Evaluated(missing=missing)

    def real(result: Any) -> float:
        if isinstance(result, complex) or isinstance(result, bool) or not isinstance(result, (int, float)):
            raise ValueError("it gives a number that is not real")
        return float(result)

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            return real(node.value)
        if isinstance(node, ast.Name):
            if node.id in CONSTANTS and node.id not in values:
                return real(CONSTANTS[node.id])
            if per_value(values[node.id]):
                raise ValueError(f"`{node.id}` is one number per value each run compares: it is read inside min(), "
                                 "max() or sum(), or the check's case names the value")
            return real(values[node.id])
        if isinstance(node, ast.UnaryOp):
            return real(_UNARY[type(node.op)](walk(node.operand)))
        if isinstance(node, ast.BinOp):
            return real(_BINARY[type(node.op)](walk(node.left), walk(node.right)))
        if isinstance(node, ast.Call):
            name = node.func.id  # type: ignore[union-attr]
            args: list[float] = []
            for a in node.args:
                if name in SPREAD_OVER and isinstance(a, ast.Name) and per_value(values.get(a.id)):
                    args.extend(real(x) for x in values[a.id])
                else:
                    args.append(walk(a))
            return real((functions.get(name) or SPECIAL_FUNCTIONS[name])(*args))
        raise ValueError(f"cannot compute {type(node).__name__}")

    try:
        value = walk(tree)
        finite = math.isfinite(value)
    except ZeroDivisionError:
        return Evaluated(problem="it divides by zero")
    except OverflowError:
        return Evaluated(problem="the number is too large")
    except (ValueError, TypeError, RecursionError, KeyError) as e:
        return Evaluated(problem=f"it cannot be computed ({e!r})")
    if not finite:
        return Evaluated(problem=f"it gives {value}")
    return Evaluated(value=value)


# --- one numeric form per kind -----------------------------------------------------------------------------------------


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _fmt(value: float) -> str:
    return f"{value:g}" if abs(value) >= 1e-4 or value == 0 else f"{value:.3g}"


def _literal(value: float) -> str:
    """``value`` as a formula writes it, exactly (``repr`` of the float, without a trailing ``.0``)."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def written_precision(value: Any) -> tuple[int, float] | None:
    """``(significant digits, half a unit of the last one)`` of ``value`` as written in the plan (the shortest form
    that reads back as the same float), or ``None`` for 0 or a value that is not a number."""
    number = _num(value)
    if number is None or number == 0 or number.is_integer():
        return None  # a whole number (101325, 299792458) is exact as written
    if Fraction(number).denominator <= 2 ** 20:
        return None  # a short binary fraction (0.015625 = 1/64) is exact as written
    try:
        dec = Decimal(repr(number)).normalize()
    except InvalidOperation:
        return None
    digits = len(dec.as_tuple().digits)
    exponent = dec.as_tuple().exponent
    if not isinstance(exponent, int):
        return None
    return digits, 0.5 * 10.0 ** exponent


def typed_precision(text: Any, value: float) -> tuple[int, float] | None:
    """``(significant digits, half a unit of the last one)`` of a number as the plan TYPED it (``"0.0174090"`` is six
    digits, not the five its float repr shows), or ``None`` when ``text`` is not a plain decimal that reads as ``value``
    (then the float's own shortest form is the only record of what was written)."""
    if not isinstance(text, str):
        return None
    try:
        dec = Decimal(text.strip())
    except InvalidOperation:
        return None
    exponent = dec.as_tuple().exponent
    if not dec.is_finite() or not isinstance(exponent, int) or dec == 0 or float(dec) != value:
        return None
    return len(dec.as_tuple().digits), float(Decimal(5).scaleb(exponent - 1))


def typed_numbers(text: str) -> dict[str, dict[str, str]]:
    """The ``expected`` and ``tolerance`` of each check of a plan.md's design block as typed there (the scalar's own text,
    by lower-cased check name); ``{}`` when the block cannot be read. The parsed plan holds floats, which have lost the
    digits the plan wrote (a trailing zero), and the digits a number was written to are the precision it claims."""
    import yaml

    from . import plan as _plan

    heading = _plan._HEADING_RE.search(text or "")
    fenced = _plan._FENCE_RE.search(text, heading.end()) if heading else None
    if fenced is None:
        return {}
    try:
        root = yaml.compose(fenced.group(1))
    except yaml.YAMLError:
        return {}

    def get(node: Any, key: str) -> Any:
        if not isinstance(node, yaml.MappingNode):
            return None
        for k, v in node.value:
            if isinstance(k, yaml.ScalarNode) and k.value == key:
                return v
        return None

    items = get(root, "oracles")
    if items is None:
        items = get(get(root, "protocol"), "oracles")
    out: dict[str, dict[str, str]] = {}
    for item in items.value if isinstance(items, yaml.SequenceNode) else []:
        name = get(item, "name")
        if not isinstance(name, yaml.ScalarNode):
            continue
        entry = {k: v.value for k in ("expected", "tolerance") if isinstance(v := get(item, k), yaml.ScalarNode)}
        out[str(name.value).strip().lower()] = entry
    return out


def disagrees(value: float, expected: float, limit: float) -> bool:
    """Whether FI's own computation ``value`` of a check's expected value is another number than the ``expected`` the plan
    typed: when they differ by more than half a unit of the last place the plan wrote (``0.99975`` is known to 5e-6), or
    by more than the check's ``limit`` when that is smaller. One value then stands for the check: a formula's value that
    lies inside the tolerance but outside what the plan wrote is still the plan's working and the typed number its
    rounding (or slip), and judging a measurement against the weaker of the two lets both be quoted. A typed 0 or a
    whole number is exact as written and is held to the tolerance only (a calculator's 1e-16 for 0 is no disagreement)."""
    if math.isclose(value, expected, rel_tol=1e-12, abs_tol=0.0):
        return False
    precision = written_precision(expected)
    reach = min(limit, precision[1]) if precision is not None else limit
    return abs(value - expected) > reach


#: A value written with fewer significant digits than a float holds is known only to the digits it is written to
#: (1.41421 for sqrt(2), 0.04978); a value of 13 digits or more is full precision. An exact one (0.5, 2, 0.25) is
#: taken out earlier (:func:`written_precision`).
_TRUNCATED_DIGITS = (1, 13)


def _criteria_on(protocol: dict[str, Any] | None, name: str, *, value_only: bool) -> list[str]:
    """The criteria that read this check (only those that take its measured value itself, ``use: value``, with
    ``value_only``): a rewrite would change the number they are judged on."""
    items = protocol.get("criteria") if isinstance(protocol, dict) else None
    out = []
    for c in items if isinstance(items, list) else []:
        if (isinstance(c, dict) and str(c.get("oracle") or "").strip().lower() == name.strip().lower()
                and (not value_only or str(c.get("use") or "").strip().lower() == "value")):
            out.append(str(c.get("name") or "?"))
    return out


# A returned key written with hyphens (``l2-ratio``) reads as a subtraction: FI cannot tell the two apart.
_HYPHEN_KEY_RE = re.compile(r"[A-Za-z_][\w]*(?:-[\w]+)+")


@dataclass
class Enforced:
    """What :func:`enforce` made of a protocol's checks: the checks (rewritten where that was safe), a sentence for
    each rewrite, and a request for the plan for each check that needs one."""
    oracles: list[dict[str, Any]]
    rewrites: list[str] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)
    #: The checks whose tolerance is smaller than half a unit of the last digit of their expected value (one dict each:
    #: ``name``, ``digits``, ``half``, ``limit``, ``relative``, ``tolerance``, ``expected``, ``expected_text``); a
    #: request is among ``requests`` for each.
    precision: list[dict[str, Any]] = field(default_factory=list)


def _describe(kind: str | None) -> str:
    return _oracle.KINDS.get(kind or "", "check")


def _in_words(oracle: dict[str, Any], protocol: Any) -> list[tuple[str, str]]:
    """The entries of a check's case that seem to name several settings in words where FI needs values: ``[(entry, text)]``.
    Only text that is no value of the study, beside a setting the study varies that the case gives no value (the entry's own
    setting, or one the case leaves out): text that says all, every, each or both, or that writes two values of such a setting. Read from
    words, so it only ever asks the plan a question; it decides no verdict."""
    own = _oracle.case_of(oracle)
    varied = _oracle.study_settings(protocol)[1] if own is not None else {}
    out: list[tuple[str, str]] = []
    for name, text in (own[0].items() if own is not None else ()):
        if not isinstance(text, str) or _oracle.says_every(text) or any(text == v for vs in varied.values() for v in vs):
            continue
        open_ones = {name: varied[name]} if name in varied else {a: v for a, v in varied.items() if a not in own[0]}
        if not open_ones:
            continue
        named = max(sum(1 for v in values if isinstance(v, str) and re.search(rf"(?<!\w){re.escape(v)}(?!\w)", text))
                    for values in open_ones.values())
        if named >= 2 or re.search(r"\b(?:all|every|each|both)\b", text, re.IGNORECASE):
            out.append((name, text))
    return out


def _settings_requests(oracle: dict[str, Any], protocol: Any) -> list[str]:
    """What the plan is asked about the settings a check is measured at: a case FI cannot read as settings of the study
    (:func:`core.oracle_check.settings_problem`), one that lists a value the study does not run
    (:func:`core.oracle_check.values_not_run`; it may be a slip), and one that seems to name several in words (:func:`_in_words`)."""
    name = str(oracle["name"]).strip()
    how = ("give each setting the study varies a value, a list of its values, or \"every\" (every value the study runs); "
           "FI then measures the check at each of the study's own settings that match")
    if (why := _oracle.settings_problem(oracle, protocol)) is not None:
        return [f"FI cannot tell at which settings to measure the check {name!r}: {why}. In its `case`, {how}."]
    varied = _oracle.study_settings(protocol)[1]
    return [f"The check {name!r} lists {', '.join(map(repr, given))} for `{entry}` in its `case`, which the study does not run "
            f"(it runs {', '.join(map(repr, varied[entry]))}). FI measures the check there as well. If the study's own values "
            "are meant, write them as `grid` writes them, or \"every\"; if a setting outside the study is meant, leave the "
            "check as it is." for entry, given in _oracle.values_not_run(oracle, protocol).items()] + [f"The check {name!r} has `{entry}: {text}` in its `case`. FI calls the simulation with that text as it is, so if "
            f"the check must hold at several settings, only one would be measured. If it must, {how} (the study varies "
            f"{', '.join(varied)}). If it is one setting, leave the check as it is."
            for entry, text in _in_words(oracle, protocol)]


def enforce(protocol: dict[str, Any] | None, *, fi_runs: bool = True,
            typed: dict[str, dict[str, str]] | None = None, fixed: dict[str, float] | None = None,
            precision_asks: bool = True) -> Enforced:
    """Hold each declared check to its kind's numeric form (see the module docstring). A check of an unrecognised
    kind is left alone (the plan's notes already say its kind is none of the six). ``fi_runs``: FI runs the simulation
    on each check's case itself and computes its formula (two scripts, the trial contract); when it does not, the
    script reports each check's number by name, so a rewritten formula would not be applied and nothing is rewritten.
    ``typed``: the numbers as the plan typed them (:func:`typed_numbers`), by lower-cased check name; the digits a value
    was written to are counted from that text when it is given. A check whose expected value FI computes itself from the
    plan's ``expected_formula`` and finds the same (see :func:`formula_agrees`; ``fixed``: the settings a formula may use,
    default those of ``protocol``) is exact however few digits the plan typed, so it is never asked about its tolerance;
    ``precision_asks=False`` leaves the digits rule out altogether (after the plan was asked once)."""
    from . import in_run as _in_run  # a late import: the copy of this file in code/fi_core has no such module beside it

    oracles = [dict(o) for o in _oracle.declared(protocol)]
    out = Enforced(oracles=oracles)
    if fi_runs:
        out.requests += [r for o in oracles for r in _settings_requests(o, protocol)]
    names_seen = [str(o["name"]).strip().lower() for o in oracles]
    for oracle in oracles:
        name = str(oracle["name"]).strip()
        kind = _oracle.kind_of(oracle)
        expected = _num(oracle.get("expected"))
        tolerance = _num(oracle.get("tolerance"))
        relative = str(oracle.get("tolerance_mode") or "").strip().lower() == "relative"
        raw_measure = oracle.get("measure")
        measure = raw_measure.strip() if isinstance(raw_measure, str) else ""
        has_case = isinstance(oracle.get("case"), dict)
        if (unreadable := unreadable_measure(oracle)) is not None:
            out.requests.append(
                f"The check {name!r} computes its number as `{measure}`, which cannot be read ({unreadable}): write "
                f"`measure` with {LANGUAGE}. A number taken over many points of one run (the largest over a range of "
                "positions or times) is worked out by the simulation, which returns it under a name of its own: "
                "`measure` is that name."
            )
            continue
        if measure and has_case and across_calls(measure):
            from . import mc_error as _mc  # a late import: core.mc_error imports this module

            # (in a study that compares values inside each run, a sum() may be over one run's numbers, one per value)
            in_run = not any(c.func.id in ACROSS_TRIALS for c in across_calls(measure)) and _in_run.of_study(protocol)  # type: ignore[attr-defined]
            if _mc.per_trial_flag(oracle) is True and not in_run:
                out.requests.append(
                    f"The check {name!r} must hold in every single trial (`per_trial: true`), but its measure `{measure}` "
                    "takes mean() or sd() or a ratio of totals over the trials, which one trial has no value for: either drop `per_trial` (the "
                    "check is then about the trials together) or write `measure` for one trial."
                )
                continue
        if measure and has_case and problem(measure) is None and (total := growing_total(measure)) and not _in_run.of_study(protocol):
            # (a study that compares values inside each run may return a number per value, whose sum is one run's)
            out.requests.append(
                f"The check {name!r} computes its number as `{measure}`: over the trials `{total}` grows with how many FI runs, "
                "and in one trial it is that number itself. Write `mean(x)` of it, or divide it by another total "
                "(`sum(x) / sum(y)`)."
            )
            continue
        if measure and has_case and problem(measure) is None and not names(measure, across=True):
            out.requests.append(
                f"The check {name!r} computes its number as `{measure}`, which takes nothing the simulation returns, so "
                "it would pass or fail without the simulation: write `measure` from the names the simulation returns."
            )
            continue
        if kind in VIOLATION_KINDS and expected is not None and expected != 0:
            what = _describe(kind)
            formula = has_case and measure and not is_name(measure) and problem(measure) is None
            users = _criteria_on(protocol, name, value_only=not relative)
            new = (f"abs(({measure}) - {_literal(expected)})" if expected > 0
                   else f"abs(({measure}) + {_literal(-expected)})") + (f" / {_literal(abs(expected))}" if relative else "")
            why_not = (
                "FI does not run this quest's checks itself (the script reports each number), so a formula would not be "
                "applied" if not fi_runs else
                f"its `measure` `{measure}` may be one returned name written with hyphens" if formula and _HYPHEN_KEY_RE.fullmatch(measure) else
                "two checks have this name" if names_seen.count(name.lower()) > 1 else
                "the rewritten formula would be too long" if formula and problem(new) else ""
            )
            if formula and not users and not why_not and tolerance is not None and tolerance >= 0:
                oracle.update(measure=new, expected=0, tolerance=tolerance)
                oracle["tolerance_mode"] = "absolute"
                out.rewrites.append(
                    f"The check {name!r} is {what}, so its number is the worst violation and it expects 0. It was "
                    f"written expecting {_fmt(expected)} for `{measure}`; FI rewrote it as `{new}`, expecting 0 within "
                    f"{_fmt(tolerance)}{' (the same tolerance, now on the relative violation)' if relative else ''}. "
                    "Its verdict is the same as before."
                )
                continue
            if users:
                how = (f"the criteria {', '.join(repr(u) for u in users)} are judged on its number, so FI did not "
                       "rewrite it (change those criteria too, so they say the same thing of the new number)")
            elif why_not:
                how = why_not
            elif not has_case:
                how = ("it has no `case`, so the script's own oracle() decides how the number is computed; give it a "
                       "`case` and write `measure` as the formula of the violation")
            elif not measure or is_name(measure):
                how = (f"its `measure` `{measure or '(none)'}` does not say whether that number is the quantity "
                       f"(which should come out {_fmt(expected)}) or already its violation (which should come out 0)")
            else:
                how = "its tolerance cannot be read"
            out.requests.append(
                f"The check {name!r} is {what}: its number must be the worst violation, 0 when the rule holds, but it "
                f"expects {_fmt(expected)} and {how}. Write `measure` as a formula of the names the simulation returns "
                f"that gives the violation (for example `abs({measure if is_name(measure) else 'ratio'} - "
                f"{_literal(expected)})` when that name is the quantity that should be {_fmt(expected)}), set "
                "`expected: 0` and an absolute `tolerance`."
            )
            continue
        if kind == "convergence_rate" and expected == 0 and tolerance is not None and tolerance > 0 and not relative:
            # "Doubling the number of terms changes the answer by at most 0.001" is no rate: its number is a change that
            # should vanish. The check stays as it was ordered, under the kind whose number is a violation; asked for "the
            # order the method should show", a plan gave up the ordered check for another one.
            oracle["kind"] = "invariant"
            out.rewrites.append(
                f"The check {name!r} was called a convergence rate but expects 0 within {_fmt(tolerance)}: its number is how "
                "much a result changes when a numerical setting is made finer, not the order of the method. FI reads it as "
                "a value that must stay the same; its measure, case, expected value and tolerance are as the plan wrote them."
            )
            continue
        if kind == "convergence_rate" and expected is not None and expected <= 0:
            out.requests.append(
                f"The check {name!r} is a convergence rate, so its number is the observed order itself and it expects the "
                f"method's order (for example 4 for classical RK4), not {_fmt(expected)}: write `measure` as the formula "
                "of the observed order and `expected` as the order the method should show."
            )
            continue
        precision = written_precision(expected)
        text = (typed or {}).get(name.lower(), {}).get("expected")
        if precision is not None and text is not None:
            precision = typed_precision(text, expected) or precision  # type: ignore[arg-type]
        if (precision_asks and precision is not None and tolerance is not None
                and not formula_agrees(oracle, fixed if fixed is not None else fixed_settings(protocol))):
            digits, half = precision
            limit = tolerance * abs(expected) if relative else tolerance  # type: ignore[arg-type]
            if digits < _TRUNCATED_DIGITS[1] and 0 <= limit < half:
                out.requests.append(
                    f"The check {name!r} expects {text or _literal(expected)}, a value written to {digits} significant digits "  # type: ignore[arg-type]
                    f"(so known only to about ±{_fmt(half)}), but its tolerance is {_fmt(limit)}"
                    f"{' (' + _fmt(tolerance) + ' of the value)' if relative else ''}: a correct simulation "
                    "would fail it. If the value is exact or known to more digits, write it with enough digits for the "
                    "tolerance (for example 0.300000, or worked out to 15 digits in its `reference`); otherwise give a "
                    "tolerance no tighter than the precision it is written to."
                )
                out.precision.append({"name": name, "digits": digits, "half": half, "limit": limit, "relative": relative,
                                      "tolerance": tolerance, "expected": expected, "expected_text": text,
                                      "request": out.requests[-1]})
    return out


#: The section of plan.md that says what FI did to the checks before anything ran (prose, never read back).
HEADING = "A second look at the checks against known answers"


def formula_agrees(oracle: dict[str, Any], fixed: dict[str, float] | None = None) -> bool:
    """Whether FI's own computation of this check's expected value, from the plan's ``expected_formula``, gives the
    ``expected`` the plan typed (the ``agrees`` state of :func:`formula_findings`). Such a check is exact: the digits the
    plan typed are not its uncertainty, so nothing is asked about its tolerance."""
    expected, limit, _mode = _oracle.limit_of(oracle)
    if expected is None or limit is None:
        return False  # (how the check's number is measured does not matter: this is about the expected value alone)
    value = _formula_result(oracle, fixed)[0]
    return value is not None and not disagrees(value, expected, limit)


def _precision_gaps_of(text: str) -> list[dict[str, Any]]:
    """The checks of a plan.md whose tolerance is smaller than half a unit of the last digit of their expected value as
    typed and whose expected value FI does not compute itself (:func:`enforce`)."""
    from . import plan as _plan

    block = _plan.raw_design_block(text)
    protocol = block.get("protocol") if isinstance(block, dict) else None
    if not isinstance(protocol, dict):
        return []
    return enforce(protocol, typed=typed_numbers(text), fixed=fixed_settings_of_design(block)).precision


def precision_gaps(text: str) -> list[str]:
    """The names of the checks of a plan.md whose tolerance is smaller than half a unit of the last digit of their
    expected value as typed, except a check whose expected value FI computes itself from the plan's formula and finds the
    same (:func:`formula_agrees`)."""
    return [str(g["name"]) for g in _precision_gaps_of(text)]


def precision_requests(text: str, names: list[str]) -> list[str]:
    """The request to the plan for each named check of a plan.md that is tighter than its expected value's digits."""
    wanted = {n.strip().lower() for n in names}
    return [g["request"] for g in _precision_gaps_of(text) if str(g["name"]).strip().lower() in wanted]


def tight_tolerance_notes(text: str, names: list[str] | None = None, added: list[str] | None = None) -> list[str]:
    """A sentence for each named check of a plan.md (every one when ``names`` is ``None``; ``added``: the checks the reply to
    the first ask added, said so in their sentence) whose tolerance is still smaller than half a unit of the last digit of
    its expected value as typed, after the plan was asked about it. Nothing is changed: the tolerance and the expected
    value stay as the plan wrote them, and the sentence says so, so a correct simulation that fails the check is not
    mistaken for a wrong one."""
    wanted = {n.strip().lower() for n in names} if names is not None else None
    new_ones = {n.strip().lower() for n in added or []}
    told: list[str] = []
    for gap in _precision_gaps_of(text):
        key = str(gap["name"]).strip().lower()
        if wanted is not None and key not in wanted:
            continue
        of_value = " of the value" if gap["relative"] else ""
        told.append(
            f"The check {gap['name']!r} expects {gap['expected_text'] or _literal(gap['expected'])}, written to "
            f"{gap['digits']} significant digits, but its tolerance {_fmt(gap['tolerance'])}{of_value} is smaller than half "
            f"a unit of the last digit (±{_fmt(gap['half'])}) and the plan, "
            f"{'which added this check in its reply and was asked about it once more' if key in new_ones else 'asked once'}"
            ", did not change it: FI kept the tolerance as the plan wrote it, so a correct simulation could still fail "
            "this check")
    return told


def apply_to_plan(text: str, *, fi_runs: bool = True,
                  precision_asks: bool = True) -> tuple[str, list[str], list[str]]:
    """``(text, rewrites, requests)``: ``text`` (a plan.md) with its design block's checks held to their kinds' forms
    (:func:`enforce`), a sentence per rewrite, and a request per check the plan has to change itself. The block is
    edited as written; a plan whose block cannot be read is returned as it is."""
    from . import plan as _plan

    found: dict[str, Enforced] = {}

    def change(block: dict[str, Any]) -> dict[str, Any] | None:
        protocol = block.get("protocol")
        if not isinstance(protocol, dict) or not isinstance(protocol.get("oracles"), list):
            return None
        enforced = enforce(protocol, fi_runs=fi_runs, typed=typed_numbers(text), fixed=fixed_settings_of_design(block),
                           precision_asks=precision_asks)
        found["e"] = enforced
        if not enforced.rewrites:
            return None
        by_name = {str(o["name"]).strip(): o for o in enforced.oracles}
        items = []
        for item in protocol["oracles"]:
            if isinstance(item, dict) and str(item.get("name") or "").strip() in by_name:
                new = by_name[str(item["name"]).strip()]
                item = {**item, **{k: new[k] for k in ("measure", "expected", "tolerance", "tolerance_mode") if k in new}}
            items.append(item)
        return {**block, "protocol": {**protocol, "oracles": items}}

    edited = _plan.edit_design_block(text, change)
    if edited is not None:
        edited = _plan.refresh_model_section(edited)
    enforced = found.get("e")
    if enforced is None:
        return text, [], []
    return (edited if edited is not None else text), (enforced.rewrites if edited is not None else []), enforced.requests


_SHOWN = ("kind", "measure", "case", "expected", "expected_formula", "tolerance", "tolerance_mode")
_TOLD = {"check": "what it checks is worded differently", "reference": "where its expected value comes from changed"}


def describe_changes(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[str]:
    """One plain sentence per check the plan added, removed or changed between two versions (by name)."""
    out = []
    for name, new in after.items():
        old = before.get(name)
        if old is None:
            out.append(f"the check {name!r} was added (expects {new.get('expected')}, computed as "
                       f"`{new.get('measure') or 'the script’s own value'}`)")
            continue
        parts = [f"{k} {old.get(k)!r} → {new.get(k)!r}" for k in _SHOWN if old.get(k) != new.get(k)]
        parts += [said for k, said in _TOLD.items() if old.get(k) != new.get(k)]
        if parts:
            out.append(f"the check {name!r} changed: " + "; ".join(parts))
    out += [f"the check {name!r} was removed" for name in before if name not in after]
    return out


def request(requests: list[str], *, last: bool = True) -> str:
    """One request to the plan for every check that is not in its kind's form (``last``: it ends the request, so it
    says what else may change; not when another part follows that says it for both)."""
    return (
        "Each check against a known answer has one numeric form, fixed by its kind: a conserved quantity or invariant, "
        "a symmetry or scaling law, or a second implementation is measured as the worst violation and expects 0; a "
        "special or limiting case, a published value, or a convergence rate is measured as the quantity itself and "
        "expects its known value. These checks do not fit:\n"
        + "\n".join(f"- {r}" for r in requests)
        + ("\nChange only these checks (and a criterion that reads one of them, when its number changes meaning), and "
           "nothing else in the plan." if last else "")
    )


# --- the expected value, computed by FI itself, before anything runs -----------------------------------------------------
#
# A plan that writes an expected value from memory can be wrong in a way no check of its written steps can see (a real
# plan wrote K(0.0670) = 1.654 where the elliptic integral is 1.5981, and every multiplication around it was right). So
# each check may carry ``expected_formula``: the expected value as ONE formula, which FI computes itself, at full
# precision, with the calculator the checks' own formulas use. Before the protocol is frozen and before any run, when no
# measured value exists, a formula that disagrees with ``expected`` by more than the check's own tolerance is put to the
# plan once; if they still disagree FI uses the formula's value (the plan's own working, computed exactly), never a
# measured one.

#: How an ``expected_formula`` is written, generated from the calculator's own function tables so the two cannot drift.
EXPECTED_FORMULA_LANGUAGE = (
    "the expected value as one formula FI can compute itself: numbers, + - * / ** %, parentheses, pi, the functions "
    f"{FUNCTION_LIST}, the special functions erf(x), erfc(x), gamma(x), lgamma(x) (the log of |gamma(x)|), j0(x) and "
    "j1(x) (also J0(x), J1(x): the Bessel functions of the first kind, not the spherical ones), ellipk(m) with m = k**2, "
    "ndtr(x) (the standard normal distribution function, P(Z <= x)), ndtri(p) (its inverse) and erfinv(y) (all "
    "as SciPy names them, so ellipk(sin(a/2)**2) for amplitude a), and the settings of the check's `case` by name; "
    "angles in radians (30 degrees is 30*pi/180)"
)


#: How a formula FI's own analysis works out (core/analysis_frame.py) is written, for the plan's model.
ANALYSIS_FORMULA_LANGUAGE = (
    "numbers, + - * / ** %, parentheses, pi, the functions "
    + ", ".join(sorted({*FUNCTIONS, *ANALYSIS_FUNCTIONS}))
    + " (min, max, sum and mean of two or more numbers) and the special functions erf(x), erfc(x), gamma(x), lgamma(x), "
    "j0(x), j1(x), ellipk(m), ndtr(x), ndtri(p) and erfinv(y)"
)


def case_numbers(oracle: dict[str, Any]) -> dict[str, float]:
    """The settings of ``oracle``'s ``case`` that are plain numbers, by name (what a formula may use)."""
    case = oracle.get("case") if isinstance(oracle.get("case"), dict) else {}
    return {str(k): float(v) for k, v in case.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


def _plain_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _scan_fixed(protocol: dict[str, Any] | None) -> tuple[dict[str, float], set[str]]:
    """``(settings by name, names given two different numbers)`` of a plan; see :func:`fixed_settings`."""
    found: dict[str, float] = {}
    clash: set[str] = set()

    def take(name: Any, value: Any) -> None:
        number = _plain_number(value)
        key = str(name).strip()
        if number is None or not key:
            return
        if key in found and found[key] != number:
            clash.add(key)
        found.setdefault(key, number)

    if isinstance(protocol, dict):
        for key in ("fixed", "constants", "controls"):
            stated = protocol.get(key)
            for name, value in (stated.items() if isinstance(stated, dict) else []):
                take(name, value)
        grid = protocol.get("grid")
        for name, values in (grid.items() if isinstance(grid, dict) else []):
            if isinstance(values, list) and len(values) == 1:
                take(name, values[0])
        block = protocol.get("optimisation")
        baseline = block.get("baseline") if isinstance(block, dict) else None
        values = baseline.get("values") if isinstance(baseline, dict) else None
        for name, value in (values.items() if isinstance(values, dict) else []):
            take(name, value)
    return found, clash


def fixed_settings(protocol: dict[str, Any] | None) -> dict[str, float]:
    """The plan's fixed numeric settings by name, from the structured places a plan states them (a threshold is a pass or fail limit, not a quantity of the model, so
    it is never one): a ``protocol.grid`` parameter with one value and ``protocol.optimisation.baseline.values`` (a design's controls given
    as ``{name, value}`` are added by :func:`fixed_settings_of_design`). Prose is never read. A name given two different
    numbers is dropped: it cannot be told which is meant."""
    found, clash = _scan_fixed(protocol)
    return {k: v for k, v in found.items() if k not in clash}


def fixed_settings_of_design(design: dict[str, Any] | None) -> dict[str, float]:
    """:func:`fixed_settings` of a design, with the controls of its ``variables`` given as ``{name, value}``. A name
    given two different numbers anywhere (the plan, or a control) is left out whole, never decided by read order."""
    if not isinstance(design, dict):
        return {}
    protocol = design.get("protocol") if isinstance(design.get("protocol"), dict) else None
    found, clash = _scan_fixed(protocol)
    variables = design.get("variables")
    controls = variables.get("controls") if isinstance(variables, dict) else None
    for item in (controls if isinstance(controls, list) else []):
        if isinstance(item, dict) and str(item.get("name") or "").strip() and _plain_number(item.get("value")) is not None:
            key, number = str(item["name"]).strip(), float(item["value"])
            if key in found and found[key] != number:
                clash.add(key)
            found.setdefault(key, number)
    return {k: v for k, v in found.items() if k not in clash}


def _kept(name: str) -> str:
    """``name`` as the calculator can hold it: a word Python reserves (``lambda``) takes a trailing underscore."""
    return f"{name}_" if keyword.iskeyword(name) and name not in ("True", "False", "None") else name


def same_kept(names: Any) -> str:
    """Two of ``names`` that :func:`_kept` holds as one (``lambda`` and ``lambda_``), as text, else ``""``."""
    found = {str(n).strip() for n in names}
    return next((f"`{n}` and `{_kept(n)}`" for n in sorted(found) if _kept(n) != n and _kept(n) in found), "")


def _renamed(text: str) -> str:
    return re.sub(r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z_0-9]*)(?![A-Za-z0-9_])",
                  lambda m: _kept(m.group(1)), text)


def _formula_result(oracle: dict[str, Any], fixed: dict[str, float] | None) -> tuple[float | None, str, list[str], str]:
    r"""``(value, why not, names it uses that nothing sets, the formula as it was read)``. A formula is read as written;
    only one that cannot be read as written is read again with its LaTeX spelled as the calculator writes it
    (``\lambda`` / ``\lambda`` -> the name ``lambda``, ``\frac``, ``\cdot``, ``\sqrt{}``, ``^``). A name is
    set by the check's ``case``, else by the plan's fixed settings (:func:`fixed_settings`); never guessed."""
    text = oracle.get("expected_formula")
    if text is None or (isinstance(text, str) and not text.strip()):
        return None, "missing", [], ""
    if isinstance(text, bool) or not isinstance(text, (str, int, float)):
        return None, "it is not a formula", [], ""
    text = str(text)
    values = {**(fixed or {}), **case_numbers(oracle)}
    result = evaluate(text, values, special=True)
    used = text
    if result.unreadable:
        from .numeric_oracle import latex_to_arithmetic

        again = latex_to_arithmetic(text, names=True).strip()
        held = _renamed(again)
        used_names = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", again))
        two = same_kept(used_names) or same_kept(n for n in values if _kept(n) in {_kept(u) for u in used_names})
        if two:
            return None, f"{two} are one name to FI's calculator: give one of them another name", [], used
        if again and (again != text or held != text):  # a name Python reserves is no LaTeX, and is held under another name
            held_values = {_kept(k): v for k, v in values.items()}
            second = evaluate(held, held_values, special=True)
            if not second.unreadable:
                result, used = second, again
                if second.missing:
                    second.missing = [m[:-1] if m.endswith("_") and keyword.iskeyword(m[:-1]) else m
                                      for m in second.missing]
    if result.value is not None:
        return result.value, "", [], used
    if result.missing:
        return (None, f"it uses {', '.join(result.missing)}, which neither the check's case nor the plan's fixed "
                      "settings give as a number", list(result.missing), used)
    return None, result.unreadable or result.problem or "it cannot be computed", [], used


def formula_value(oracle: dict[str, Any], fixed: dict[str, float] | None = None) -> tuple[float | None, str]:
    """``(value, "")`` the check's ``expected_formula`` computes, or ``(None, why not)``; why is ``"missing"`` when the
    check has none. ``fixed``: the plan's fixed numeric settings (:func:`fixed_settings`), used for a name the check's
    ``case`` does not set."""
    value, why, _missing, _used = _formula_result(oracle, fixed)
    return value, why


#: Said to the plan, and in plan.md, about a formula that can be read two ways.
AMBIGUOUS_WHY = ("it can be read two ways: write it so it can only be read one way (angles in radians with pi, log10 or "
                 "ln named, ellipk(k**2))")


#: The characters a worked sum can be written with; a run of them to the left of an ``=`` is where its expression is.
_SUM_CHARS = re.compile(r"[0-9A-Za-z_.+\-*/() ]+$")
#: A number written right after an ``=`` (and not the start of a longer expression).
_STATED = re.compile(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?![\w.%]|,\d|\s*[-+*/^(%])")
#: How far back from an ``=`` a sum is looked for: a sum is short, the prose before it need not be read.
_SUM_REACH = 200
#: A number or a sum that is a range or a date (``10-20``, ``2024-10-15``), not a subtraction.
_RANGE = re.compile(r"^\d+(?:-\d+)+$")


def _unit_written(text: str) -> float:
    """How far a stated number may be from the sum it gives, by how it is written: one unit of the last decimal written
    (``3.4486`` 1e-4, ``2.9e3`` 100: a decimal may be cut off), half a unit of a whole number (``22026`` 0.5, ``2900`` 50:
    rounded to the nearest; trailing zeros of a whole number are not counted as digits)."""
    mantissa, _, exponent = text.lower().lstrip("+-").partition("e")
    scale = 10.0 ** int(exponent) if exponent else 1.0
    if "." in mantissa:
        return 10.0 ** -len(mantissa.split(".", 1)[1]) * scale
    zeros = len(mantissa) - len(mantissa.rstrip("0"))
    return 0.5 * 10.0 ** zeros * scale if mantissa.strip("0") else 0.5 * scale


def stated_arithmetic(text: Any) -> list[dict[str, Any]]:
    """The sums ``text`` (a reference, a derivation) works out, ``<expression of numbers, constants and the formula's
    functions> = <number>``, that FI can compute itself and that come out as another number than the one stated:
    ``{"expression", "stated", "value"}``. The stated number may differ from the value by one unit of its last written
    digit (a rounded or a cut-off result); a stated 0 is a claim of exactly zero. Only what is plainly a sum is read: an
    expression that holds a name (a variable, a word) or a function FI could read two ways (a bare ``log``), one written
    with ``^`` or a thousands separator, a percent, a range or a date is never judged."""
    from . import oracle_triage as _triage

    out: list[dict[str, Any]] = []
    text = str(text or "")
    for m in re.finditer(r"(?<![<>=!])=(?![=>])", text):
        right = _STATED.match(text[m.end():])
        before = text[max(0, m.start() - _SUM_REACH):m.start()]
        left = _SUM_CHARS.search(before)
        if right is None or left is None:
            continue
        run = left.group(0)
        ahead = before[:left.start()].rstrip()
        if ahead.endswith("^") or (ahead.endswith(",") and run[:1].isdigit()):
            continue  # a power (10^3) or a thousands separator (1,000) the formula language does not read
        stated = float(right.group(1))
        # The longest piece of the run that is a sum on its own, starting where a word or the run begins.
        starts = [0] + [i + 1 for i, c in enumerate(run) if c == " "]
        for i in starts:
            piece = run[i:].strip()
            if not piece or re.search(r"[-+*/^(]\s*$", run[:i]) or (i and piece[0] in "+-*/"):
                continue
            if not re.search(r"[-+*/]|\w\(", piece) or names(piece) or _RANGE.match(piece) or _triage.ambiguous(piece):
                continue
            result = evaluate(piece, {})
            if result.value is None:
                continue
            # A number written to four digits or more is known only to them, and the sum carries that to its result
            # (2.006 * 1.654 is not good to more than the digits of 2.006 and 1.654).
            carried = sum(p[1] / abs(float(c)) for c in re.findall(r"(?<![\w.])\d+\.\d*(?:[eE][-+]?\d+)?|(?<![\w.])\.\d+", piece)
                          if float(c) != 0 and (p := written_precision(float(c))) and p[0] >= 4)
            operands = [abs(float(c)) for c in re.findall(r"\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+", piece)] or [1.0]
            unit = 1e-9 * max(operands) if stated == 0 else _unit_written(right.group(1))
            slack = max(unit, 1e-9 * abs(stated), 1e-12) + carried * abs(result.value)
            if abs(result.value - stated) > slack:
                out.append({"expression": piece, "stated": right.group(1), "value": result.value})
            break
    return out


def formula_findings(protocol: dict[str, Any] | None, fixed: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """What FI's own computation of each check's expected value found, for the checks FI may correct that can be judged
    (a number ``expected`` and a ``tolerance``): ``{"name", "state", ...}`` with ``state`` ``agrees``, ``missing``,
    ``unusable`` (``why``), ``ambiguous`` (a disagreeing formula that can be read two ways: never applied) or ``differs``
    (``value``, ``expected``). A check whose number is a violation, expecting 0
    by its form, has no formula to compute. ``fixed``: the plan's fixed settings a formula may use by name (default: those
    of ``protocol``, :func:`fixed_settings`); an ``unusable`` finding names the ``names`` nothing sets."""
    from . import oracle_triage as _triage

    if fixed is None:
        fixed = fixed_settings(protocol)

    found: list[dict[str, Any]] = []
    for oracle in _oracle.declared(protocol):
        # A sum the plan works out in its own words (a reference, a derivation) is computed too: the plan's own hand
        # arithmetic can be wrong where its `expected_formula` is right (a stated 3.4486 where the sum gives 3.4519).
        # Only the keys that hold such a working-out are read (the reference keys and `derivation`), not every text
        # field of the check (its name, its case words, a note).
        for key in (*_oracle._REFERENCE_KEYS, "derivation"):
            value = oracle.get(key)
            if not isinstance(value, str):
                continue
            for sw in stated_arithmetic(value):
                found.append({"name": str(oracle["name"]).strip(), "state": "arithmetic", **sw})
        expected, limit, _mode = _oracle.limit_of(oracle)
        if expected is None or limit is None or not _triage.correctable(oracle):
            continue
        name = str(oracle["name"]).strip()
        value, why, unset, used = _formula_result(oracle, fixed)
        if value is None:
            found.append({"name": name, "state": "missing" if why == "missing" else "unusable", "why": why,
                          "formula": str(oracle.get("expected_formula") or ""), "names": unset})
        elif disagrees(value, expected, limit):
            formula = str(oracle.get("expected_formula"))
            if _triage.ambiguous(used or formula):
                # A formula that can be read two ways (sin(30) for 30 degrees, a bare log, ellipk of a modulus) is never
                # used to change `expected`: FI's reading may not be the plan's.
                found.append({"name": name, "state": "ambiguous", "value": value, "expected": expected,
                              "formula": formula, "why": AMBIGUOUS_WHY})
            else:
                found.append({"name": name, "state": "differs", "value": value, "expected": expected,
                              "formula": formula})
        else:
            found.append({"name": name, "state": "agrees", "value": value, "expected": expected})
    return found


def moved_expected(before: list[dict[str, Any]], after: list[dict[str, Any]],
                   fixed: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """The checks whose ``expected`` a rewrite of the plan moved away from what the check's own ``expected_formula`` computes,
    when the number it had before agreed with that formula: ``{"name", "was" (the rewrite's number), "now" (the earlier
    one), "formula", "value" (what the formula computes)}``.

    A plan asked to change one check is rewritten whole, and its model can change another check's number on the way (a real
    plan went from 2.97934584 to 2.9803286656 for a check nobody asked about, the formula unchanged). The earlier number
    agreed with the plan's own formula, so it comes back. Only a check whose formula, case and measure are the same before and
    after is looked at (a changed definition is a change of the check, not a slip), and only where FI's own computation of the
    formula was usable both times; no measured value is read. Nothing here changes a tolerance."""
    def key(o: Any) -> str:
        return str(o.get("name") or "").strip() if isinstance(o, dict) else ""

    def read(o: Any) -> Any:
        # A rewrite by a model is raw text: `tolerance: 1e-06` is a string to YAML (a float is `1.0e-06`).
        if not isinstance(o, dict):
            return o
        out_o = dict(o)
        for k in ("expected", "tolerance"):
            if isinstance(out_o.get(k), str):
                try:
                    out_o[k] = float(out_o[k])
                except ValueError:
                    pass
        return out_o

    earlier = {key(o): read(o) for o in before if key(o)}
    out: list[dict[str, Any]] = []
    for o in (read(x) for x in after):
        b = earlier.get(key(o))
        if b is None or not isinstance(o, dict):
            continue
        if any(b.get(k) != o.get(k) for k in ("expected_formula", "case", "measure")) or not o.get("expected_formula"):
            continue
        exp_b, lim_b, _mode_b = _oracle.limit_of(b)
        exp_a, lim_a, _mode_a = _oracle.limit_of(o)
        if exp_b is None or exp_a is None or lim_a is None or lim_b is None or exp_a == exp_b:
            continue
        value_b, _why_b = formula_value(b, fixed)
        value_a, _why_a = formula_value(o, fixed)
        if value_b is None or value_a is None:
            continue
        # (By the tolerance alone, not :func:`disagrees`: an earlier number that lay within the tolerance of the formula
        # is the one to put back even if the plan wrote it to more digits than the formula reproduces.)
        agreed = abs(value_b - exp_b) <= lim_b or math.isclose(value_b, exp_b, rel_tol=1e-12, abs_tol=0.0)
        agrees = abs(value_a - exp_a) <= lim_a or math.isclose(value_a, exp_a, rel_tol=1e-12, abs_tol=0.0)
        if agreed and not agrees:
            out.append({"name": key(o), "was": exp_a, "now": exp_b, "formula": str(o["expected_formula"]), "value": value_a})
    return out


def _digits(value: float) -> str:
    return f"{value:.12g}"


def formula_request(findings: list[dict[str, Any]], *, last: bool = True, fixed: dict[str, float] | None = None) -> str:
    """The part of the one request to the plan about the expected values FI computed itself: a check with no usable
    formula, and one whose formula gives another number than its ``expected`` (both numbers shown: no measured value
    exists yet). ``""`` when every check agrees."""
    lines = []
    for f in findings:
        if f["state"] == "missing":
            lines.append(f"- {f['name']!r}: give `expected_formula`.")
        elif f["state"] == "unusable" and f.get("names"):
            lines.append(f"- {f['name']!r}: its `expected_formula` `{f['formula']}` uses {', '.join(f['names'])}, which "
                         "are neither settings of this check's `case` with one number nor fixed settings of the plan. Give the "
                         "value of each of these names (add it to the check's `case`), or write the formula with numbers. When "
                         "the case gives one of them several values, the check expects another number at each: write "
                         "one check for each value, or let `measure` give the difference from the formula, expecting 0.")
        elif f["state"] == "unusable":
            lines.append(f"- {f['name']!r}: its `expected_formula` `{f['formula']}` cannot be computed ({f['why']}); give "
                         "one that can.")
        elif f["state"] == "ambiguous":
            lines.append(f"- {f['name']!r}: its `expected_formula` `{f['formula']}` {f['why']}; FI reads it as "
                         f"{_digits(f['value'])} while `expected` says {_digits(f['expected'])}. Give it in a form that "
                         "can only be read one way, and the corrected `expected` if the formula is right.")
        elif f["state"] == "arithmetic":
            lines.append(f"- {f['name']!r}: it states `{f['expression']} = {f['stated']}`, but FI computes "
                         f"{f['expression']} as {_digits(f['value'])}. Correct the number wherever the check uses it "
                         "(its reference, `measure`, `expected`, `expected_formula`), or the expression if that is wrong.")
        elif f["state"] == "differs":
            lines.append(f"- {f['name']!r}: FI computed your `expected_formula` `{f['formula']}`: it gives "
                         f"{_digits(f['value'])}, but `expected` says {_digits(f['expected'])}. Give the corrected "
                         "`expected` and `expected_formula`.")
    if not lines:
        return ""
    return (
        "FI works out each expected value itself before anything runs, from a formula the plan gives: "
        f"{EXPECTED_FORMULA_LANGUAGE}. A name in a formula must be a setting of that check's `case`"
        + (f" or one of the plan's fixed settings ({', '.join(f'{k} = {_digits(v)}' for k, v in sorted(fixed.items()))})"
           if fixed else " (the plan states no fixed setting by name)")
        + f"; any other name cannot be computed. `expected` must be the number that formula gives, to full precision (a special "
        "function's value written from memory is the usual mistake: let the formula compute it).\n" + "\n".join(lines)
        + ("\nChange only these checks, and nothing else in the plan." if last else ""))


def apply_formulas(text: str, refused: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
    """``(text, corrections)``: ``text`` (a plan.md) with each check's ``expected`` set to what its ``expected_formula``
    computes where the two still disagree (:func:`disagrees`: by more than the typed number's own written precision or the check's tolerance); ``tolerance``, ``tolerance_mode``,
    ``case`` and ``measure`` are never touched. Each correction is ``{"name", "was", "now", "formula"}``.

    FI never makes an edit to its own plan that the reader then refuses: each check is corrected on its own, and a
    correction after which the plan no longer reads (another part of the plan, such as a metric's reference, agrees with the
    typed number) is not applied; the check keeps the number the plan wrote. Those are added to ``refused`` (when given) as
    ``{"name", "typed", "formula_value", "formula", "why"}``, the plan's own words for what no longer read."""
    from . import plan as _plan

    done: list[dict[str, Any]] = []
    readable_before = _plan.parse(text).design is not None

    def one(name: str, found: dict[str, Any]) -> Any:
        def change(block: dict[str, Any]) -> dict[str, Any] | None:
            protocol = block.get("protocol")
            if not isinstance(protocol, dict) or not isinstance(protocol.get("oracles"), list):
                return None
            items = [{**item, "expected": found["value"]}
                     if isinstance(item, dict) and str(item.get("name") or "").strip() == name else item
                     for item in protocol["oracles"]]
            return {**block, "protocol": {**protocol, "oracles": items}}
        return change

    def wrong_in(current: str) -> dict[str, dict[str, Any]]:
        design = _plan.raw_design_block(current)
        protocol = design.get("protocol") if isinstance(design, dict) else None
        if not isinstance(protocol, dict) or not isinstance(protocol.get("oracles"), list):
            return {}
        return {f["name"]: f for f in formula_findings(protocol, fixed_settings_of_design(design))
                if f["state"] == "differs"}

    current = text
    for name, found in wrong_in(text).items():
        edited = _plan.edit_design_block(current, one(name, found))
        if edited is None:
            continue
        after = _plan.parse(edited)
        if readable_before and after.design is None:
            if refused is not None:
                refused.append({"name": name, "typed": found["expected"], "formula_value": found["value"],
                                "formula": found["formula"], "why": after.error or ""})
            continue
        current = edited
        done.append({"name": name, "was": found["expected"], "now": found["value"], "formula": found["formula"]})
    if not done:
        return text, []
    return _plan.refresh_model_section(current), done


# --- a test run of the checks before the study -------------------------------------------------------------------------

#: How far apart (a factor) a value and a non-zero expected value must be to read as a different definition.
_ORDERS = 100.0


def mismatch(oracle: dict[str, Any], value: Any, formula_problem: str = "", *, engine: bool = True,
             broad: bool = True) -> str | None:
    """A sentence when the number a check measured on its test run says the plan and the simulation mean different
    things by it (its definition, not the simulation, looks wrong), or ``None``. A value within its tolerance is never
    a mismatch; one that is simply outside it is the simulation's to explain (a repair), not this. ``broad``: also
    name the reciprocal and a count of the case (:func:`unit_multiple`), which the card says but the test run, whose
    sentences go to the plan as a request, does not."""
    name = str(oracle.get("name") or "?").strip()
    raw_measure = oracle.get("measure")
    measure = raw_measure.strip() if isinstance(raw_measure, str) else ""
    if formula_problem and engine:
        return (f"the check {name!r} computes its number as `{measure}`, and on its case {formula_problem}: the formula "
                "or the case does not fit what the simulation returns")
    number = _num(value)
    expected, limit, _mode = _oracle.limit_of(oracle)
    if number is None or expected is None or limit is None or abs(number - expected) <= limit:
        return None
    kind = _oracle.kind_of(oracle)
    # A formula FI computed states the representation (the plan chose it); a bare name or the script's own number does not.
    stated = engine and bool(measure) and not is_name(measure) and problem(measure) is None
    outer_abs = stated and _outer_call(measure) == "abs"
    tight = limit < abs(expected) / 10 if expected != 0 else True
    if kind in VIOLATION_KINDS and expected != 0 and tight and abs(number) <= max(limit, 1e-12):
        return (f"the check {name!r} is {_describe(kind)} and expects {_fmt(expected)}, but its test run measured "
                f"{_fmt(number)}: that reads as the violation (0 when the rule holds) where the plan expects the "
                "quantity itself (a ratio of 1, say)")
    if kind in VIOLATION_KINDS and expected == 0 and not outer_abs and abs(number - 1.0) <= max(limit, 1e-12):
        return (f"the check {name!r} is {_describe(kind)} and expects 0 (its worst violation), but its test run measured "
                f"{_fmt(number)}: that reads as a ratio that is kept at 1, not as a violation")
    multiple = unit_multiple(oracle, number, broad=broad)
    if multiple:
        return multiple
    if expected != 0 and number == 0:
        return (f"the check {name!r} expects {_fmt(expected)}, but its test run measured exactly 0: either the simulation "
                "returns another quantity than the one the check means, or it fails to compute it; which one must follow "
                "from the check's `reference`, not from this number")
    if expected != 0 and number != 0:
        ratio = abs(number / expected)
        if ratio >= _ORDERS or ratio <= 1 / _ORDERS:
            orders = abs(math.log10(ratio))
            return (f"the check {name!r} expects {_fmt(expected)}, but its test run measured {_fmt(number)}, about "
                    f"{orders:.0f} orders of magnitude away: either a unit or a representation differs (a per cent and a "
                    "fraction, a sum and a mean, a step-size limit and the value at a finite step) or the simulation is "
                    "wrong; which one must follow from the check's `reference`, not from this number")
        if (number > 0) != (expected > 0) and abs(abs(number) - abs(expected)) <= limit:
            return (f"the check {name!r} expects {_fmt(expected)}, but its test run measured {_fmt(number)}: the same "
                    "size with the other sign, so either the simulation or the check has the sign the other way; the "
                    "check's sign must follow from its `reference`, not from this number")
    return None


#: The factors one representation of a quantity differs from another by, and how a person says each.
_UNIT_FACTORS: tuple[tuple[float, str, str], ...] = (
    (100.0, "100", "a per cent and a fraction"),
    (1e3, "1000", "two units a thousand apart (milli- and the unit, or the unit and kilo-)"),
    (1e6, "10^6", "two units a million apart (micro- and the unit, or the unit and mega-)"),
    (1e9, "10^9", "two units a billion apart (nano- and the unit, or the unit and giga-)"),
    (2 * math.pi, "2π", "an angular frequency and a frequency (radians and cycles)"),
)


#: Case keys that count things a total sums over (a total and a mean differ by one of them).
_COUNT_KEY = re.compile(r"^(n|N|num|count|size|samples?|trials?|runs?|reps?|replicates?|agents?|particles?|customers?|"
                        r"nodes?|individuals?|people|population|members?|items?)$|^(n|num)_|_count$|^n[A-Z]")


def unit_multiple(oracle: dict[str, Any], value: Any, *, broad: bool = True) -> str | None:
    """A sentence when a measured value that fails its check would pass it after one of the usual changes of
    representation: times or divided by 100 (a per cent and a fraction), 1000, 10^6 or 10^9 (a unit prefix), 2π (an
    angular frequency and a frequency), the reciprocal (a rate and a time), or a whole-number count of the check's own
    case (a total and a mean over N; ``broad`` only, with the reciprocal). ``None`` otherwise. Only when the converted
    value lands within the check's own tolerance (never on a ratio that is merely close to a factor), the gap is at
    least ten tolerances (a factor the tolerance can tell apart), and never for an expected value of 0. Said, never a
    verdict: the check still fails."""
    number = _num(value)
    expected, limit, _mode = _oracle.limit_of(oracle)
    if number is None or expected is None or limit is None or number == 0 or expected == 0:
        return None
    if abs(number - expected) < 10 * limit:
        return None
    name = str(oracle.get("name") or "?").strip()

    def fits(x: float) -> bool:
        return abs(x - expected) <= limit

    factors = list(_UNIT_FACTORS)
    case = oracle.get("case")
    for key, n in (case.items() if isinstance(case, dict) and broad else []):
        count = _num(n)
        if (count is not None and count >= 2 and float(count).is_integer() and _COUNT_KEY.search(str(key))
                and count not in (f for f, _t, _d in factors)):
            factors.append((count, f"{key}={_fmt(count)}", f"a total and a mean over the case's {key}={_fmt(count)}"))
    head = f"the check {name!r} expects {_fmt(expected)}, but its test run measured {_fmt(number)}"
    for factor, shown, what in factors:
        if fits(number / factor):
            return (f"{head}, which is {shown} times the expected value: it looks like {what} (divided by {shown} it "
                    "would pass); which side is right must follow from the check's `reference`, not from this number")
        if fits(number * factor):
            return (f"{head}, which is 1/{shown} of the expected value: it looks like {what} (times {shown} it would "
                    "pass); which side is right must follow from the check's `reference`, not from this number")
    if broad and abs(abs(expected) - 1) > limit and fits(1 / number):
        return (f"{head}, which is the reciprocal of the expected value: it looks like a rate and a time (or a quantity "
                "and its inverse); which side is right must follow from the check's `reference`, not from this number")
    return None


def _outer_call(text: str) -> str:
    """The function the whole formula is an argument of (``abs`` for ``abs(a - b)``), or ``""``."""
    tree, _ = _tree(text, across=True)
    body = tree.body if tree is not None else None
    return body.func.id if isinstance(body, ast.Call) and isinstance(body.func, ast.Name) else ""


def mismatches(oracles: list[dict[str, Any]], checks: list[dict[str, Any]] | None) -> list[str]:
    """The :func:`mismatch` sentences for the checks of one run of the oracle gate (``checks`` as the gate records
    them: name, value, ``measured_by``, and ``formula_problem`` for a formula FI computed that gave no number; a check
    the script reported is read for its value only, never for text of its own)."""
    by_name = {str(c.get("name") or "").strip().lower(): c for c in checks or [] if isinstance(c, dict)}
    out = []
    for oracle in oracles:
        check = by_name.get(str(oracle.get("name") or "").strip().lower())
        if check is None:
            continue
        engine = check.get("measured_by") == "engine"
        why = mismatch(oracle, check.get("value"), str(check.get("formula_problem") or "") if engine else "",
                       engine=engine, broad=False)
        if why:
            out.append(why)
    return out


def passes_on(oracle: dict[str, Any], returned: Any, case: Any = None) -> bool | None:
    """Whether ``oracle`` (as the plan now states it) passes on the values the simulation returned at the test run
    on ``case`` (``None`` when that cannot be told: no values kept, a check now run on another case, a formula they do
    not answer, no numbers to judge by). A change to a check that makes the test run's own number pass is shown to the
    person as exactly that."""
    if not isinstance(returned, dict) or not returned or oracle.get("case") != case:
        return None
    measure = oracle.get("measure")
    if not isinstance(measure, str) or not measure.strip():
        return None
    measure = measure.strip()
    value = _num(returned.get(measure)) if measure in returned else evaluate(measure, returned).value
    expected, limit, _mode = _oracle.limit_of(oracle)
    if value is None or expected is None or limit is None:
        return None
    return abs(value - expected) <= limit


def dry_run_request(found: list[str]) -> str:
    """The one request to the plan after a test run of the checks showed a definition mismatch."""
    return (
        "A test run of the checks against known answers, made before the study, measured numbers whose size says the "
        "plan and the simulation mean different things by these checks:\n"
        + "\n".join(f"- {f[0].upper()}{f[1:]}." for f in found)
        + "\nFor each, look at the check's definition: the quantity it measures, its units and representation, and how "
        "its number is computed (`measure`, a formula of the names the simulation returns). If the definition was "
        "wrong, correct it and keep the kind's form (the worst violation expecting 0 for an invariant, a symmetry or a "
        "second implementation; the quantity itself for the others), and say in `reference` how the expected value "
        "follows. If the definition is right, leave the check exactly as it is: the simulation is then what gets "
        "repaired. Never set an expected value to the number measured here, and never make a check pass by changing "
        "its case or by computing its number from nothing the simulation returns. Change only these checks (and a "
        "criterion that reads one of them, when its number changes meaning), and nothing else in the plan."
    )
