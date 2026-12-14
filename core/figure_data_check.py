"""A figure must be drawn from the run's results, not from numbers typed into the plotting code.

``typed_series`` reads a script with ``ast`` (it is never run) and finds every plotting call whose data is a literal
list or tuple of three or more numbers, or a name that is bound only to such a literal: ``ax.plot(xs, [4, 5, 6, 8])`` with
``xs`` a literal list. Axis limits and ticks, reference lines (``axhline``, ``axvline``, a line through two points, a
line ``y = x``), annotations and the colour, size and style arguments are not data and are left alone.

A script with such a call is sent back once or twice to draw the figure from the run's saved results. When it still has
one, the figures it saves are not used: ``figures_to_drop`` says which (the one the call is saved into, when the
script's own ``savefig`` names it, otherwise every figure the script saves), and the paper says so in its limitations.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Methods that draw data: the arguments they are given are what the figure shows.
PLOT_METHODS = frozenset({
    "plot", "scatter", "bar", "barh", "errorbar", "fill_between", "fill_betweenx", "step", "stairs", "stem", "hist",
    "semilogx", "semilogy", "loglog", "imshow", "matshow", "contour", "contourf", "pcolormesh", "pcolor", "hexbin",
    "boxplot", "violinplot", "pie", "polar", "plot_surface", "plot_wireframe", "scatter3D", "plot3D", "stackplot",
    "lineplot", "scatterplot", "barplot", "histplot", "boxplot", "violinplot", "heatmap", "pointplot", "regplot",
})
#: Keywords that carry data (everything else, colour, size, label, alpha, style, bins, levels, is not data).
DATA_KEYWORDS = frozenset({
    "x", "y", "z", "height", "width", "bottom", "left", "y1", "y2", "x1", "x2", "yerr", "xerr", "data", "X", "Y", "Z", "C",
    "weights", "values",
})
_ARRAY_MAKERS = frozenset({"array", "asarray", "asanyarray", "list", "tuple"})
MIN_NUMBERS = 3
#: What FI reads from a script and a redraw of its figures must therefore keep.
KEEP_MARKS = ("RESULT_JSON", "FI_ORACLE", "FI_REPLICATE_SEED", "FI_TRIALS", "FI_BEST_DESIGN", "FI_RAW_DIR", "FI_OPTIMISATION",
              "FI_EXTREMES", "fi_extremes.draw(", "def run_cell", "def run_trial", "def oracle", ".savefig(")
_LINE_METHODS = frozenset({"plot", "step", "semilogx", "semilogy", "loglog", "scatter"})


@dataclass
class TypedSeries:
    """One plotting call that draws numbers typed into the code."""

    script: str
    line: int
    call: str
    argument: str
    count: int
    #: File names the figure is saved as, when the script's own ``savefig`` names it; ``None`` when that cannot be told.
    saved_as: set[str] | None = None
    #: Every file name the script's ``savefig`` calls give as a plain string: the figures it saves, for when the file a
    #: call is saved into cannot be told.
    script_saves: set[str] = field(default_factory=set)

    def says(self) -> str:
        return (f"{self.script} line {self.line}: {self.call}() draws {self.argument}, {self.count} numbers typed into "
                "the code, not the run's results")


@dataclass
class _Scope:
    node: ast.AST
    bindings: dict[str, list[ast.AST | None]] = field(default_factory=dict)


def _numeric(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _numeric(node.operand)
    return False


def _literal_count(node: ast.AST) -> int:
    """How many numbers a literal list or tuple holds (nested ones counted), or 0 when anything in it is not a number
    typed into the code."""
    if isinstance(node, ast.Call) and isinstance(node.func, (ast.Attribute, ast.Name)) and node.args:
        name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        if name in _ARRAY_MAKERS and all(k.arg == "dtype" for k in node.keywords):
            return _literal_count(node.args[0])
        return 0
    if isinstance(node, (ast.List, ast.Tuple)):
        total = 0
        for item in node.elts:
            if _numeric(item):
                total += 1
            elif isinstance(item, (ast.List, ast.Tuple)):
                inner = _literal_count(item)
                if inner == 0:
                    return 0
                total += inner
            else:
                return 0
        return total
    return 0


def _flat_values(node: ast.AST) -> list[float] | None:
    if isinstance(node, ast.Call) and node.args:
        return _flat_values(node.args[0])
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    out: list[float] = []
    for item in node.elts:
        if _numeric(item):
            try:
                out.append(float(ast.literal_eval(item)))
            except (ValueError, TypeError):
                return None
        else:
            inner = _flat_values(item)
            if inner is None:
                return None
            out.extend(inner)
    return out


def _scope_bindings(scope: ast.AST) -> dict[str, list[ast.AST | None]]:
    """Every way each name is bound inside ``scope`` (not inside a function or class nested in it): the assigned value
    when it is a plain ``name = value``, ``None`` for any other binding (a loop, an unpacking, an argument, ``+=``)."""
    out: dict[str, list[ast.AST | None]] = {}

    def add(name: str, value: ast.AST | None) -> None:
        out.setdefault(name, []).append(value)

    def targets(node: ast.AST) -> None:
        if isinstance(node, ast.Name):
            add(node.id, None)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for item in node.elts:
                targets(item)
        elif isinstance(node, ast.Starred):
            targets(node.value)

    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        a = scope.args
        for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, *([a.vararg] if a.vararg else []), *([a.kwarg] if a.kwarg else [])]:
            add(arg.arg, None)
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                add(node.name, None)
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    add(target.id, node.value)
                else:
                    targets(target)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            if isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
                add(node.target.id, node.value)
            else:
                targets(node.target)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            targets(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    targets(item.optional_vars)
        elif isinstance(node, ast.NamedExpr):
            targets(node.target)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                add((alias.asname or alias.name).split(".")[0], None)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            add(node.name, None)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                add(name, None)
        elif isinstance(node, ast.comprehension):
            targets(node.target)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _typed_name(name: str, scopes: list[dict[str, list[ast.AST | None]]]) -> int:
    """The number of numbers a name holds when every binding of it (in the innermost scope that binds it) is a literal."""
    for bindings in scopes:
        if name in bindings:
            values = bindings[name]
            counts = [(_literal_count(v) if v is not None else 0) for v in values]
            return min(counts) if counts and all(c >= MIN_NUMBERS for c in counts) else 0
    return 0


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else "ax"
        return f"{base}.{func.attr}"
    return getattr(func, "id", "")


def _saves_after(scope_body: list[ast.stmt], line: int) -> set[str] | None:
    """The file names ``savefig`` is given in the same block, after ``line`` (the first one), or ``None`` when no
    ``savefig`` in it names a file with a string the code holds."""
    best: tuple[int, set[str] | None] | None = None
    for stmt in scope_body:
        for node in ast.walk(stmt):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "savefig"
                    and node.lineno >= line and node.args):
                first = node.args[0]
                # Only a file name written out as a string: a built-up name (an f-string, a variable) cannot be told.
                names = ({Path(first.value).name} if isinstance(first, ast.Constant) and isinstance(first.value, str)
                         and "." in first.value else set())
                if best is None or node.lineno < best[0]:
                    best = (node.lineno, names or None)
    return best[1] if best else None


def typed_series(source: str, script: str = "experiment.py") -> list[TypedSeries]:
    """The plotting calls in ``source`` that draw numbers typed into the code. Never raises: a script that does not parse
    has none to report (it fails on its own)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    module_bindings = _scope_bindings(tree)
    found: list[TypedSeries] = []

    def visit(scope: ast.AST, chain: list[dict[str, list[ast.AST | None]]], body: list[ast.stmt]) -> None:
        own = _scope_bindings(scope) if scope is not tree else module_bindings
        scopes = [own, *chain] if scope is not tree else [own]
        stack = list(ast.iter_child_nodes(scope))
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(node, scopes, node.body)
                continue
            if isinstance(node, (ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in PLOT_METHODS:
                _read_call(node, scopes, body)
            stack.extend(ast.iter_child_nodes(node))

    def literal_of(arg: ast.AST, scopes: list[dict[str, list[ast.AST | None]]]) -> tuple[int, list[float] | None]:
        if isinstance(arg, ast.Name):
            n = _typed_name(arg.id, scopes)
            values = None
            for bindings in scopes:
                if arg.id in bindings:
                    only = bindings[arg.id]
                    values = _flat_values(only[0]) if only and only[0] is not None else None
                    break
            return n, values
        n = _literal_count(arg)
        return (n, _flat_values(arg)) if n >= MIN_NUMBERS else (0, None)

    def _read_call(call: ast.Call, scopes: list[dict[str, list[ast.AST | None]]], body: list[ast.stmt]) -> None:
        data: list[tuple[str, ast.AST]] = []
        for i, arg in enumerate(call.args):
            data.append((f"argument {i + 1}", arg))
        for kw in call.keywords:
            if kw.arg in DATA_KEYWORDS:
                data.append((f"`{kw.arg}=`", kw.value))
        typed = [(label, arg, *literal_of(arg, scopes)) for label, arg in data]
        typed = [t for t in typed if t[2] >= MIN_NUMBERS]
        if not typed:
            return
        # The settings along the horizontal axis written out (``ax.plot([1, 2, 4], results["y"])``) are labels for numbers
        # that come from the run: only the numbers drawn against them have to be the run's.
        if [t[0] for t in typed] == ["argument 1"] and len(call.args) >= 2 and not any(
                literal_of(a, scopes)[0] >= MIN_NUMBERS for a in call.args[1:]):
            return
        # A line through the same typed numbers on both axes (y = x) is a reference line, not a result.
        if (call.func.attr in _LINE_METHODS and [t[0] for t in typed[:2]] == ["argument 1", "argument 2"]  # type: ignore[union-attr]
                and typed[0][3] is not None and typed[0][3] == typed[1][3]):
            return
        label, _arg, count, _values = typed[-1]
        found.append(TypedSeries(script=script, line=call.lineno, call=_call_name(call), argument=label, count=count,
                                 saved_as=_saves_after(body, call.lineno)))

    visit(tree, [], tree.body)
    every = {Path(n.args[0].value).name for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "savefig" and n.args
             and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)}
    for f in found:
        f.script_saves = every
    return sorted(found, key=lambda s: s.line)


def fi_figure_bodies(text: str) -> dict[str, tuple[int, int, str]]:
    """For a derive.py of the analysis FI writes (core/analysis_frame.py): each figure function of the study's
    (``figure_<id>``, which FI calls and whose figure FI saves) with its first and last line and the file FI saves it as, read
    from the frame's own ``FIGURES``. Empty for any other script."""
    from . import skeleton as _skeleton

    if not _skeleton.has_analysis_frame(text):
        return {}
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return {}
    files: dict[str, str] = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FIGURES" for t in node.targets)):
            try:
                declared = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                declared = {}
            if isinstance(declared, dict):
                files = {f"figure_{i}": Path(str((v or {}).get("file") or f"{i}.png")).name
                         for i, v in declared.items() if isinstance(v, dict)}
    return {node.name: (node.lineno, getattr(node, "end_lineno", node.lineno) or node.lineno, files[node.name])
            for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in files}


def typed_series_of_script(text: str, name: str) -> list[TypedSeries]:
    """The plotting calls of one script that draw numbers typed into the code: a script that saves a figure, or a derive.py of
    the analysis FI writes whose figure functions FI saves (a call inside ``figure_<id>`` is laid to that figure's file)."""
    bodies = fi_figure_bodies(text)
    if ".savefig(" not in text and not bodies:
        return []
    typed = typed_series(text, name)
    if bodies:
        every = {file for _a, _b, file in bodies.values()}
        for t in typed:
            inside = [file for first, last, file in bodies.values() if first <= t.line <= last]
            if inside:
                t.saved_as = {inside[0]}
            t.script_saves = t.script_saves | every
    return typed


def typed_series_in(code_dir: Path) -> dict[Path, list[TypedSeries]]:
    """Each top-level script of ``code_dir`` that draws a figure (it saves one, or it is a derive.py whose figure functions FI
    saves) and has a plotting call drawing numbers typed into the code (read, never run): ``{script path: findings}``."""
    found: dict[Path, list[TypedSeries]] = {}
    code_dir = Path(code_dir)
    for path in sorted(code_dir.glob("*.py")) if code_dir.is_dir() else []:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        typed = typed_series_of_script(text, path.name)
        if typed:
            found[path] = typed
    return found


def figures_to_drop(findings: list[TypedSeries], saved: list[str]) -> list[str]:
    """The saved figure files a script's typed-in series are in: exactly the file the call's own ``savefig`` names (a figure
    in another format of the same name is a different file and stays). When that file cannot be told, the figures this
    script saves (its own ``savefig`` names), and only when it names none, every saved figure."""
    if not findings:
        return []
    names = {Path(n).name for n in saved}
    drop: set[str] = set()
    for f in findings:
        if f.saved_as is not None:
            drop |= names & f.saved_as
        elif f.script_saves and names & f.script_saves:
            drop |= names & f.script_saves
        else:
            return sorted(names)
    return sorted(drop)


def directive(findings: list[TypedSeries]) -> str:
    """What to tell a repair about the figures drawn from typed-in numbers: plain, naming each call and line."""
    lines = [f"- {f.says()}" for f in findings[:12]]
    return (
        "A FIGURE SHOWS NUMBERS TYPED INTO THE CODE: a figure must be drawn from what the run computed, so a reader can "
        "trust that it shows the results. These plotting calls draw literal lists of numbers:\n" + "\n".join(lines)
        + "\n\nDraw each of these figures from the run's saved results instead: read the values from the raw results files "
        "the simulation wrote (or from the values the analysis already holds), and pass those to the plotting call. Do "
        "not replace one typed list with another, and do not change anything else (the analysis, the printed "
        "RESULT_JSON, the other figures). A reference or theory curve is no exception: when FI's drawing calls draw the figure, "
        "draw it as a reference of the plan (`fig.ref(panel, \"<reference id>\")`); otherwise compute it from its formula; never "
        "type its values. Reference lines (a limit, a target, y = x) and axis limits may "
        "stay as they are. Return only the functions you change in `functions` (each one whole; FI keeps every other line)."
    )


def plain_note(removed: list[str], where: list[TypedSeries]) -> str:
    """The sentence for the paper's limitations when figures were left out, and for run.log."""
    names = ", ".join(f"figures/{n}" for n in removed) or "the figure(s) it saves"
    calls = "; ".join(f.says() for f in where[:4])
    return (f"{names} {'was' if len(removed) == 1 else 'were'} left out: the code that drew "
            f"{'it' if len(removed) == 1 else 'them'} used numbers typed into the code rather than the run's results "
            f"({calls}).")


def record(removed: list[str], where: list[TypedSeries]) -> dict[str, Any]:
    return {"removed_figures": removed, "calls": [f.says() for f in where], "note": plain_note(removed, where)}
