"""A setting the code reads must be a setting the study has.

The simulation is called once per cell of the protocol's grid, and the analysis reads each cell back from FI's record
(``entry["cell"]``). A read of a name the grid does not have gives the default silently (``cell.get("x", 80.0)``), so one
misspelt name (the grid says ``rate``, the code reads ``rate_hz``) makes a whole axis collapse to one value with no
error anywhere. This reads the code with ``ast`` (it is never run) and finds every read of a setting by a name that is
not among the names the plan gives: the grid's axes, the settings the plan fixes, and the keys of the cases its
checks run at.

What is read is the cell FI hands the code, followed from where FI hands it (:func:`_provenance`, over all the files of one
check), and nothing else: no read is judged because of what a variable is called. FI hands its cell to the code in two
ways only: as the first parameter of the trial contract's entry points (``run_cell`` / ``run_trial``,
``core/trial_runner.py``) and in its per-cell record (``<expression>["cell"]`` / ``<expression>.get("cell")``, how the
analysis reads a cell out of FI's record). From there FI follows the dict through names assigned from it or from a copy
of it (``dict(cell)``, ``dict(cell, k=v)``, ``{**cell, "k": v}``, ``DEFAULTS | cell``, ``copy.deepcopy(cell)``) and through the calls of the code's own functions and
classes that it resolves for certain (also ``functools.partial(f, cell)`` / an executor's ``pool.submit(f, cell)``): a
parameter the cell reaches holds it whatever it is called. A call through a variable or a table (``fn(cell)`` after ``for
fn in CHECKS``, ``TABLE[k](cell)``) reaches the functions the table it comes from lists (:meth:`_Calls.dispatched`); any other
call FI cannot resolve for certain (a name bound twice, ``map(f, [cell])``, a thread's ``target``) reaches nothing. A dict FI never handed to the
code is not judged, however it is called: the ``cell`` parameter of a helper that is given the results of a run, a
``settings`` dict the code builds itself, a loop variable called ``cell`` over the script's own summaries.

What a name holds is decided at each place of the code, not once for the function (:class:`_Flow`): a name holds the
cell only where a binding that can reach the place gives it the cell, through branches, loops, ``try``, ``break`` and
``continue``, and nested functions. One name may hold the cell in one loop and a dict of the code's own in another, and
each read is judged by what the name holds there. A key the code gives a copy itself (``clone = dict(cell, extra=1)``,
``clone["extra"] = 1``) is the code's own where every way to the read gives it. A copy the code then adds keys to that
FI cannot name (``{**entry["cell"], **entry["metrics"]}``, ``row.update(results)``, ``row[name] = ...``) may hold any
name the code writes: a read of it is judged when it can hide a misspelt setting (a default, a ``"k" in row`` test, a caught
error) and no dict of the code is given that name anywhere. What the code puts under the
cell (``{**DEFAULTS, **cell}``) is read only where the cell lacks the name: every read of it is a read with a default.
What the trace does not see is not judged: a dict the code fills from the cell afterwards (``full = dict(DEFAULTS)``,
then ``full.update(cell)``), an attribute the cell is stored in, a cell kept in a tuple or a dict with something else, a
function called by a string. A list the code appends copies of the cell to is followed, and so is a loop over it, and so
is what a function returns to a call FI resolves for certain.

The repair guard (:func:`substituted`) is handed one file, with no other file to follow the cell through, and keeps the
name rule for its own question: a parameter named ``cell`` / ``setting`` / ``settings`` holds a setting.

What counts as a read: ``setting["k"]`` and ``setting.get("k"[, default])`` with a literal ``k``. Names written in a
chain of fallbacks (``cell.get("a", cell.get("b", 1.0))``, ``cell.get("a") or cell.get("b")`` or ``cell["a"] if "a" in cell
else cell["b"]``) are one read that is satisfied by any one of them, so a code that accepts several spellings is flagged
only when none of them is a name the study has. The fields of FI's per-cell record itself (``cell``, ``key``, ``metrics``
...) are not settings. The check is conservative: a read with a fallback value of a name that is like none of the study's
settings is an optional setting the study never sets, and is left alone; a computed key, ``in`` tests, ``**`` spreads and
a function called by a string are not followed.

A constant the plan itself defines is not a setting the study lacks. ``cell.get("baseline_rate", 80.0)`` reads a name the grid does
not have, and its only likeness to the swept ``rate`` is a shared word; when the plan states that very number as the value of that name (a structured field, or one short clause such as
the name's words "of 80") (``a declared baseline rate of 80``), the fallback IS the plan's constant (:func:`plan_defined`)
and is left alone. A name spelt almost like a swept setting (``rat``) is still a collapsed axis, whatever the plan says. And a repair
never turns the plan's constant into the swept setting: :func:`substituted` finds that, and a repair that does it is not kept.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import optimise_search as _search
from .stop_power import READ

#: What a fault found here rests on (core/stop_power.py): FI's reading of the script's text.
SOURCE = READ

#: Names that hold one setting (one cell of the grid).
SETTING_NAMES = frozenset({"cell", "setting", "settings"})
#: The trial contract's entry points: their first parameter is the setting.
ENTRIES = ("run_cell", "run_trial")
#: The fields of the per-cell record FI writes for the analysis (``raw/trials.json``): not settings.
RECORD_FIELDS = frozenset({"cell", "key", "planned", "ok", "failed", "metrics", "trials", "rows", "values", "never_read"})
#: The fields FI adds to the record of a study that compares values inside each run (core/in_run.py): names only such a
#: study has.
IN_RUN_RECORD_FIELDS = frozenset({"level", "compared_in_each_run"})
_GET = frozenset({"get", "pop", "setdefault"})


@dataclass(frozen=True)
class Read:
    """One read of a setting: the names it accepts (a chain of fallbacks is one read), where, and its default."""

    script: str
    line: int
    keys: tuple[str, ...]
    default: str
    fallback: bool = False
    quiet: bool = True  # a name that is not there can pass without an error (``.get``, a guarded ``x["k"]``)
    planned: int | None = None  # set for a fixed count of runs per setting (:func:`counts`): what the protocol says
    origin: str = ""  # what makes FI take the dict the read is made on for its cell (:func:`_origin`), in words

    def says(self, supplied: list[str]) -> str:
        if self.planned is not None:
            return (f"{self.script} line {self.line}: fixes the number of runs per setting at {self.default} "
                    f"(`{self.keys[0]}`); the protocol runs {self.planned}")
        named = " or ".join(f"`{k}`" for k in self.keys)
        fallback = f" (and gives {self.default} when it is not there)" if self.default else ""
        have = ", ".join(f"`{n}`" for n in supplied[:8]) or "none"
        why = f" (FI takes this dict for the study's own setting because {self.origin})" if self.origin else ""
        return f"{self.script} line {self.line}: reads the setting {named}{fallback}; the study's settings are {have}{why}"


def _const_str(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _text(node: ast.AST | None) -> str:
    try:
        return ast.unparse(node)[:40] if node is not None else ""
    except Exception:  # noqa: BLE001
        return ""


def _is_record_get(node: ast.AST) -> bool:
    """``<x>["cell"]`` or ``<x>.get("cell"[, d])``: the cell of one entry of FI's per-cell record."""
    if isinstance(node, ast.Subscript):
        return _const_str(node.slice) == "cell"
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and bool(node.args) and _const_str(node.args[0]) == "cell")


def _read_of(node: ast.AST, flow: _Flow) -> tuple[str, ast.AST | None] | None:
    """``(the key, the default expression)`` when ``node`` reads a setting by a literal key the code did not give it itself,
    else ``None``."""
    key: str | None = None
    default: ast.AST | None = None
    base: ast.AST | None = None
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        base, key = node.value, _const_str(node.slice)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _GET and node.args:
        base, key, default = node.func.value, _const_str(node.args[0]), node.args[1] if len(node.args) > 1 else None
    held = flow.cell(base)
    return (key, default) if key is not None and held and key not in held.own else None


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _params(fn: ast.AST) -> list[str]:
    args = fn.args  # type: ignore[attr-defined]
    return [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                            *(x for x in (args.vararg, args.kwarg) if x is not None))]


def _locals(fn: ast.AST) -> set[str]:
    """The names a function binds itself (its parameters, and names it assigns that it does not declare ``nonlocal``
    or ``global``): inside it, they are not the enclosing function's."""
    own = set(_params(fn))
    declared: set[str] = set()
    nodes = _own_nodes(fn)
    # a comprehension's variable is the comprehension's own, not the function's
    looped = {id(n) for c in nodes if isinstance(c, ast.comprehension) for n in ast.walk(c.target)}
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and id(node) not in looped:
            own.add(node.id)
        elif isinstance(node, (ast.Nonlocal, ast.Global)):
            declared.update(node.names)
        elif isinstance(node, _FUNCTIONS[:2]) or isinstance(node, ast.ClassDef):
            own.add(node.name)
    return own - declared


def _given_settings(fn: ast.AST, outer: ast.AST, flow: _Flow, parent: dict[int, ast.AST]) -> dict[str, Held]:
    """The parameters of ``fn`` (in ``outer``, already walked by ``flow``) that are handed a setting, with what they hold: by a
    default (``lambda t, c=cell: ...``, ``def f(c=cell)``), or, for a lambda, by a call of it with one (``(lambda c:
    ...)(cell)``, or ``f(cell)`` after ``f = lambda c: ...`` in ``outer``). A lambda's parameter is not a setting by its name: the
    ``cell`` of ``max(rows, key=lambda cell: cell["score"])`` is one of the rows."""
    positional = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
    handed = [*zip(positional[::-1], fn.args.defaults[::-1]), *zip((a.arg for a in fn.args.kwonlyargs), fn.args.kw_defaults)]
    up = parent.get(id(fn))
    calls = [up] if isinstance(up, ast.Call) and up.func is fn else []
    if isinstance(up, ast.Assign) and up.value is fn and len(up.targets) == 1 and isinstance(up.targets[0], ast.Name):
        name = up.targets[0].id
        calls += [n for n in _own_nodes(outer) if isinstance(n, ast.Call) and _is_name(n.func, name)]
    for call in calls:
        handed += [*zip(positional, call.args), *((k.arg, k.value) for k in call.keywords if k.arg)]
    given: dict[str, Held] = {}
    for name, arg in handed:
        if got := flow.cell(arg):
            given[name] = _join(given.get(name), got)  # type: ignore[assignment]
    return given


@dataclass(frozen=True)
class Provenance:
    """Where FI's cell surely goes in the code of one check (:func:`_provenance`): ``{(script, line, column, parameter):
    what it holds}`` for each function parameter some call hands the cell to, or a copy of it, with the keys the code gives
    the copy itself in every call that does (``helper(dict(cell, extra=1))``). A function is the one its call reaches
    (:class:`_Calls`), not every function of that name.

    ``via``: the first call FI followed the cell through to that parameter, in words (:func:`_origin`)."""

    holders: dict[tuple[str, int, int, str], Held]
    via: dict[tuple[str, int, int, str], str]
    #: what a call (by the id of its node) gives back, when the function it reaches returns the cell or a copy of it
    returned: dict[int, Held]
    #: every key the code writes in any dict, by a literal name (:func:`_written`)
    writes: frozenset[str] = frozenset()


def _written(trees: dict[str, ast.Module]) -> frozenset[str]:
    """Every name the code gives a value under in some dict: ``{"k": v}``, ``x["k"] = v``, ``dict(k=v)``, ``x.update(k=v)``."""
    out: set[str | None] = set()
    for node in (n for tree in trees.values() for n in ast.walk(tree)):
        if isinstance(node, ast.Dict):
            out.update(map(_const_str, node.keys))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            out.add(_const_str(node.slice))
        elif isinstance(node, ast.Call) and _callee(node.func) in ("dict", "update"):
            out.update(k.arg for k in node.keywords)
    return frozenset(k for k in out if k)


def _where(script: str, fn: ast.AST) -> tuple[str, int, int]:
    """A function's identity in the code of one check: its script and where its ``def`` starts."""
    return script, int(getattr(fn, "lineno", 0)), int(getattr(fn, "col_offset", 0))


def _callee(func: ast.AST) -> str | None:
    """The name a call expression calls: ``f`` of ``f(..)``, ``mod.f(..)`` and ``self.f(..)``."""
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None


def _module_of(script: str) -> str:
    """``pkg/model.py`` -> ``pkg.model``; ``pkg/__init__.py`` -> ``pkg``."""
    dotted = script.replace("\\", "/").removesuffix(".py").replace("/", ".")
    return dotted.removesuffix(".__init__")


class _Calls:
    """The code's own functions and classes, and which of them a call reaches.

    A call is resolved for certain only through names bound exactly once (:meth:`reached`, :func:`_binding_index`): a bare
    ``f(..)`` reaches the ``f`` of the nearest scope that binds the name, when that scope binds it once and with a
    ``def``, a ``class`` or an import (a nested function, then the functions around it, then its script, then what its
    ``from m import f`` names in the script that is module ``m``; also ``import f as g``, then ``g(..)``); a name the
    calling scope binds once, to a function (``g = f``, :func:`_provenance`), calls that function; ``m.f(..)`` after
    ``import m`` (or ``from pkg import m``) reaches the ``f`` module ``m`` binds once; a method called on its class
    (``Model.run(..)``), on an object of a known class (``Model().run(..)``, ``obj.run(..)`` after one ``obj =
    Model(..)``) or on the method's own receiver (``self.run(..)``: that class's ``run``, or the one it inherits, unless
    a subclass overrides it) reaches that class's method; a class ``Cls(..)`` reaches its ``__init__``. This is not all
    of Python's lookup: a name bound twice (``def helper`` then ``helper = ...``, an import then ``K = Other``, a
    ``global`` write), an object of unknown class, a star import, a module that is not one of the code's scripts or a
    name re-exported by a package is not resolved.

    A call that is not resolved for certain reaches nothing: FI does not guess which function it is, and a parameter never
    holds the cell because of what it is called."""

    _SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.Module)

    def __init__(self, trees: dict[str, ast.Module]) -> None:
        self.defs: dict[str, list[tuple[str, ast.AST]]] = {}  # every function and method, by name
        self.classes: dict[str, list[tuple[str, ast.ClassDef]]] = {}
        self.top: dict[str, set[str]] = {}  # per script: the functions and classes its module body defines
        self.imports: dict[str, dict[str, tuple[str, str | None]]] = {}  # per script: name -> (module, its name there)
        self.modules: dict[str, str] = {s: _module_of(s) for s in trees}
        self.trees = trees
        self.methods: set[int] = set()  # the functions defined in a class body
        self.decorated: dict[int, set[str]] = {}  # a method's decorators: staticmethod / classmethod
        self.owner: dict[int, ast.AST] = {}  # a function, lambda or class -> the scope it is defined in
        self.class_of: dict[int, ast.ClassDef] = {}  # a method -> its class
        self.script_of: dict[int, str] = {}
        #: (scope, name) -> what the scope binds to that name: a function or class defined there, or an import
        #: ``(module, its name there)`` (``None`` for ``import m``)
        self.binds: dict[tuple[int, str], list[ast.AST | tuple[str, str | None]]] = {}
        self._own_locals: dict[int, set[str]] = {}
        #: per name a module body assigns a dict, list, tuple or set written out: (script, the names in it)
        self.tables: dict[str, list[tuple[str, set[str]]]] = {}
        for script, tree in trees.items():
            for stmt in tree.body:
                if (isinstance(stmt, ast.Assign) and isinstance(stmt.value, (ast.Dict, ast.List, ast.Tuple, ast.Set))):
                    names = {x.id for x in ast.walk(stmt.value) if isinstance(x, ast.Name)}
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            self.tables.setdefault(t.id, []).append((script, names))
        self._bound: dict[int, dict[str, list[ast.AST]]] = {}
        for script, tree in trees.items():
            top = self.top.setdefault(script, set())
            imported = self.imports.setdefault(script, {})
            stack: list[tuple[ast.AST, ast.AST]] = [(tree, tree)]
            while stack:
                node, scope = stack.pop()
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                        self.owner[id(child)] = scope
                        self.script_of[id(child)] = script
                        if not isinstance(child, ast.Lambda):
                            self.binds.setdefault((id(scope), child.name), []).append(child)
                            if scope is tree:
                                top.add(child.name)
                        if isinstance(child, ast.ClassDef):
                            self.classes.setdefault(child.name, []).append((script, child))
                        elif not isinstance(child, ast.Lambda):
                            self.defs.setdefault(child.name, []).append((script, child))
                            if isinstance(scope, ast.ClassDef):
                                self.methods.add(id(child))
                                self.class_of[id(child)] = scope
                                self.decorated[id(child)] = {_callee(d) or "" for d in child.decorator_list}
                        stack.append((child, child))
                        continue
                    if isinstance(child, (ast.Import, ast.ImportFrom)):
                        for a in child.names:
                            if a.name == "*":
                                continue
                            if isinstance(child, ast.Import):
                                bound, entry = a.asname or a.name.split(".")[0], (a.name if a.asname else a.name.split(".")[0], None)
                            else:
                                bound, entry = a.asname or a.name, (child.module or "", a.name)
                            imported[bound] = entry
                            self.binds.setdefault((id(scope), bound), []).append(entry)
                    stack.append((child, scope))

    def _scripts(self, module: str) -> set[str]:
        """The scripts that are module ``module`` (``pkg.model`` is ``pkg/model.py``, also under a folder above it)."""
        return {s for s, m in self.modules.items() if module and (m == module or m.endswith("." + module))}

    def receiver(self, func: ast.AST, fn: ast.AST, ctor: bool, scope: ast.AST | None = None) -> bool:
        """Whether Python hands the function's first parameter the object itself (the receiver), whatever the parameter is
        called: a constructor's ``__init__``, a class method, and a method called on an object (``obj.run(..)``, also
        ``self.run(..)``); not a static method, a plain function, or a method called on its class (``Model.run(obj, ..)``,
        which hands the receiver as its first argument; the class also under another name, ``K.run(..)`` after ``from m
        import Model as K``, when ``scope`` is given)."""
        if ctor:
            return True
        if id(fn) not in self.methods or "staticmethod" in self.decorated.get(id(fn), set()):
            return False
        if "classmethod" in self.decorated.get(id(fn), set()):
            return True
        if not isinstance(func, ast.Attribute):
            return True
        on_class = isinstance(func.value, ast.Name) and func.value.id in self.classes
        return not (on_class or (scope is not None and self._class(func.value, scope) is not None))

    # ---- resolution by structure -----------------------------------------------------------------------------------------

    def _locals_of(self, scope: ast.AST) -> set[str]:
        if id(scope) not in self._own_locals:
            self._own_locals[id(scope)] = _locals(scope)
        return self._own_locals[id(scope)]

    def _once(self, scope: ast.AST, name: str) -> bool:
        """Whether ``scope`` binds ``name`` exactly once, in any way (:func:`_binding_index`)."""
        return len(self.bindings(scope, name)) == 1

    def bindings(self, scope: ast.AST, name: str) -> list[ast.AST]:
        """:func:`_binding_index` of ``scope``, kept for the life of this object: the places that bind ``name``."""
        if id(scope) not in self._bound:
            self._bound[id(scope)] = _binding_index(scope)
        return self._bound[id(scope)].get(name, [])

    def _lookup(self, name: str, scope: ast.AST | None) -> list[ast.AST | tuple[str, str | None]] | None:
        """What ``name`` is where ``scope`` reads it: the binding of the nearest scope around it that binds the name, when
        that scope binds it exactly once and with a ``def``, a ``class`` or an import (a class body is not seen from its
        methods). ``None`` when the nearest scope that binds it does so in another way (a parameter, an assignment, a
        loop) or more than once (``def helper`` then ``helper = ...``, an import then an assignment), or nothing binds it."""
        s = scope
        while s is not None:
            if not isinstance(s, ast.ClassDef):
                got = self.binds.get((id(s), name))
                if got:
                    return got if self._once(s, name) else None
                if not isinstance(s, ast.Module) and name in self._locals_of(s):
                    return None
            s = self.owner.get(id(s))
        return None

    def _module_binds(self, module: str, name: str) -> list[ast.AST | tuple[str, str | None]] | None:
        """What the module body of the script that is ``module`` binds to ``name``; ``None`` when that is not one script."""
        scripts = self._scripts(module)
        if len(scripts) != 1:
            return None
        tree = self.trees[next(iter(scripts))]
        got = self.binds.get((id(tree), name), [])
        return got if not got or self._once(tree, name) else None

    def _targets(self, bound: list[ast.AST | tuple[str, str | None]] | None, attr: str | None = None,
                 depth: int = 0) -> tuple[list[tuple[str, ast.AST, bool]], bool] | None:
        """The functions a call of what ``bound`` holds reaches (of its attribute ``attr`` when given), and whether that is
        certain; ``None``: the code does not say."""
        if not bound or len(bound) != 1 or depth > 2:
            return None
        one = bound[0]
        if isinstance(one, tuple):  # an import
            module, name = one
            if name is None:  # ``import m`` then ``m.attr(..)``
                return self._targets(self._module_binds(module, attr), None, depth + 1) if attr else None
            if attr:  # ``from pkg import m`` then ``m.attr(..)``: m is a module, or a class of pkg
                inner = self._module_binds(f"{module}.{name}" if module else name, attr)
                if inner is not None:
                    return self._targets(inner, None, depth + 1)
                return self._targets(self._module_binds(module, name), attr, depth + 1)
            return self._targets(self._module_binds(module, name), None, depth + 1)
        if isinstance(one, ast.ClassDef):
            return self._method(one, attr, overrides=False) if attr else self._method(one, "__init__", overrides=False, ctor=True)
        if attr is None and isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return [(self.script_of[id(one)], one, False)], True
        return None

    def _bases(self, cls: ast.ClassDef) -> tuple[list[ast.ClassDef], bool]:
        """The code's classes ``cls`` names as its bases, and whether each base name is one class (or none of the code's)."""
        out: list[ast.ClassDef] = []
        sure = True
        for b in cls.bases:
            name = b.id if isinstance(b, ast.Name) else b.attr if isinstance(b, ast.Attribute) else None
            found = [c for _s, c in self.classes.get(name or "", [])]
            sure = sure and len(found) <= 1
            out.extend(found)
        return out, sure

    def _find(self, cls: ast.ClassDef, name: str, seen: set[int]) -> tuple[list[ast.AST], bool]:
        """The method ``name`` of ``cls``, its own or the first base's that has one; and whether that is certain."""
        if id(cls) in seen:
            return [], True
        seen.add(id(cls))
        own = [m for m in cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == name]
        if own:
            return own, self._once(cls, name)
        bases, sure = self._bases(cls)
        for base in bases:
            got, ok = self._find(base, name, seen)
            if got:
                return got, ok and sure
        return [], sure

    def _method(self, cls: ast.ClassDef, name: str, overrides: bool,
                ctor: bool = False) -> tuple[list[tuple[str, ast.AST, bool]], bool] | None:
        """The method ``name`` a call on ``cls`` (or, with ``overrides``, on an object that may be of a subclass of it)
        reaches. ``ctor``: the class itself is called (``Cls(..)``), which calls its ``__init__``; a class without one in
        the code reaches none. ``Cls.__init__(obj, ..)`` is a call of a method on its class, not a constructor."""
        found, sure = self._find(cls, name, set())
        if overrides:
            todo, seen = [cls.name], {cls.name}
            while todo:
                parent = todo.pop()
                for _s, sub in (x for xs in self.classes.values() for x in xs):
                    names = {b.id if isinstance(b, ast.Name) else b.attr if isinstance(b, ast.Attribute) else "" for b in sub.bases}
                    if parent in names and sub.name not in seen:
                        seen.add(sub.name)
                        todo.append(sub.name)
                        found += [m for m in sub.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == name]
        if not found:
            return ([], sure) if ctor else None
        return [(self.script_of[id(m)], m, ctor) for m in found], sure and len(found) == 1

    def _class(self, expr: ast.AST, scope: ast.AST | None) -> ast.ClassDef | None:
        """The one class of the code that ``expr`` names where ``scope`` reads it (``Model``, ``mod.Model``)."""
        if isinstance(expr, ast.Name):
            bound = self._lookup(expr.id, scope)
        elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            outer = self._lookup(expr.value.id, scope)
            if not outer or len(outer) != 1 or not isinstance(outer[0], tuple):
                return None
            module, name = outer[0]
            bound = self._module_binds(module if name is None else (f"{module}.{name}" if module else name), expr.attr)
        else:
            return None
        for _hop in range(3):  # ``from m import Model``, followed a few hops (two scripts may import it from each other)
            if not (bound and len(bound) == 1 and isinstance(bound[0], tuple)):
                break
            module, name = bound[0]
            bound = self._module_binds(module, name) if name is not None else None
        return bound[0] if bound and len(bound) == 1 and isinstance(bound[0], ast.ClassDef) else None

    def _instance_of(self, name: str, scope: ast.AST | None) -> tuple[ast.ClassDef, bool] | None:
        """The class of the object ``name`` holds where ``scope`` reads it, and whether a subclass may stand in: the
        method's own receiver (``self`` / ``cls``; a subclass may override), or a name the scope assigns once an object of
        a known class (``obj = Model(..)``; exactly that class)."""
        s = scope
        while isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if name in self._locals_of(s):
                if name in _params(s):
                    params = [a.arg for a in (*s.args.posonlyargs, *s.args.args)]
                    cls = self.class_of.get(id(s))
                    if (cls is not None and params and params[0] == name
                            and "staticmethod" not in self.decorated.get(id(s), set())):
                        return cls, True
                    return None
                got = _assignments_of(name, _own_nodes(s))
                if got and len(got) == 1 and isinstance(got[0], ast.Call) and self._once(s, name):
                    cls = self._class(got[0].func, s)
                    return (cls, False) if cls is not None else None
                return None
            s = self.owner.get(id(s))
            while isinstance(s, ast.ClassDef):
                s = self.owner.get(id(s))
        return None

    def _resolve(self, func: ast.AST, scope: ast.AST | None) -> tuple[list[tuple[str, ast.AST, bool]], bool] | None:
        if isinstance(func, ast.Name):
            return self._targets(self._lookup(func.id, scope))
        if not isinstance(func, ast.Attribute):
            return None
        value = func.value
        if isinstance(value, ast.Call):  # ``Model(..).run(..)``
            cls = self._class(value.func, scope)
            return self._method(cls, func.attr, overrides=False) if cls is not None else None
        if not isinstance(value, ast.Name):
            return None
        bound = self._lookup(value.id, scope)
        if bound:  # ``Model.run(..)``, ``m.f(..)``
            return self._targets(bound, func.attr)
        held = self._instance_of(value.id, scope)
        if held is not None:  # ``self.run(..)``, ``obj.run(..)``
            return self._method(held[0], func.attr, overrides=held[1])
        return None

    def reached(self, script: str, func: ast.AST,
                scope: ast.AST | None = None) -> list[tuple[str, ast.AST, bool]]:
        """``(script, function, is a constructor's __init__)`` for each function of the code a call of ``func`` in ``scope``
        reaches for certain (see the class); none when the call is not resolved: a function FI cannot name is not
        followed."""
        resolved = self._resolve(func, scope) if scope is not None else None
        return resolved[0] if resolved is not None and resolved[1] else []

    def dispatched(self, func: ast.AST, scope: ast.AST) -> list[tuple[str, ast.AST, bool]]:
        """The functions a call through a variable or a table (``fn(cell)`` after ``for fn in CHECKS`` or ``fn = TABLE[k]``,
        ``TABLE[k](cell)``) may reach: the functions the module-level table it comes from (a dict, list, tuple or set the
        module body assigns to a name) lists. The callee is not named at the call, so the cell surely reaches one of them,
        not which. A call that names its callee (:meth:`reached`), a parameter (what its caller passes is not known here), an
        attribute of an object, and a table that is not written out in a module body reach nothing."""
        roots: set[str] = set()
        if isinstance(func, ast.Subscript):
            roots = {n.id for n in ast.walk(func) if isinstance(n, ast.Name)}
        elif isinstance(func, ast.Name):
            held = [s for s in self._enclosing(scope) if func.id in self._locals_of(s)]
            if self._lookup(func.id, scope) is not None or not held or func.id in _params(held[0]):
                return []
            for n in _own_nodes(held[0]):
                if isinstance(n, (ast.For, ast.comprehension)) and any(_is_name(t, func.id) for t in ast.walk(n.target)):
                    roots |= {x.id for x in ast.walk(n.iter) if isinstance(x, ast.Name)}
                elif isinstance(n, ast.Assign) and any(_is_name(t, func.id) for t in n.targets):
                    roots |= {x.id for x in ast.walk(n.value) if isinstance(x, ast.Name)}
        out: list[tuple[str, ast.AST, bool]] = []
        for name in roots:
            for script, listed in self.tables.get(name, []):
                out += [(script, fn, False) for f in listed if f in self.top.get(script, set()) and len(self.defs.get(f, [])) == 1
                        for _s, fn in self.defs[f] if not isinstance(fn, ast.ClassDef)]
        return out

    def _enclosing(self, scope: ast.AST) -> list[ast.AST]:
        out: list[ast.AST] = []
        s: ast.AST | None = scope
        while s is not None:
            if isinstance(s, _FUNCTIONS):
                out.append(s)
            s = self.owner.get(id(s))
        return out

    def hands_on(self, func: ast.AST, scope: ast.AST) -> bool:
        """Whether a call of ``func`` in ``scope`` calls its first argument with the rest: ``functools.partial`` through its
        import (``functools.partial`` after ``import functools``, ``partial`` after ``from functools import partial``), and
        ``pool.submit`` on a name bound once to a ``concurrent.futures`` executor (``pool = ThreadPoolExecutor(..)``, ``with
        ProcessPoolExecutor(..) as pool``), each name bound exactly once where the call reads it. Any other ``partial`` or
        ``submit`` (the code's own function or method of that name, an object of unknown kind) is a call like any other."""
        if isinstance(func, ast.Name):
            return self._lookup(func.id, scope) == [("functools", "partial")]
        if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)):
            return False
        if func.attr == "partial":
            return self._lookup(func.value.id, scope) == [("functools", None)]
        return func.attr == "submit" and self._executor(func.value.id, scope)

    def _executor(self, name: str, scope: ast.AST | None) -> bool:
        """Whether ``name``, where ``scope`` reads it, is bound exactly once, by ``name = <executor>(..)`` or ``with
        <executor>(..) as name``, in the nearest scope that binds it (:meth:`_executor_class`)."""
        s = scope
        while s is not None:
            if not isinstance(s, ast.ClassDef):
                got = self.bindings(s, name)
                if got:
                    if len(got) != 1 or not isinstance(got[0], ast.Name):
                        return False
                    target, value = got[0], None
                    for n in _own_nodes(s):
                        if isinstance(n, ast.Assign) and len(n.targets) == 1 and n.targets[0] is target:
                            value = n.value
                        elif isinstance(n, ast.AnnAssign) and n.target is target:
                            value = n.value
                        elif isinstance(n, ast.withitem) and n.optional_vars is target:
                            value = n.context_expr
                    return isinstance(value, ast.Call) and self._executor_class(value.func, s)
            s = self.owner.get(id(s))
        return False

    def _executor_class(self, expr: ast.AST, scope: ast.AST) -> bool:
        """Whether ``expr`` is ``concurrent.futures``' ``ThreadPoolExecutor`` or ``ProcessPoolExecutor`` through its import:
        the name imported from ``concurrent.futures``, or the attribute of ``concurrent.futures`` imported as a module
        (``import concurrent.futures [as cf]``, ``from concurrent import futures``)."""
        if isinstance(expr, ast.Name):
            return self._lookup(expr.id, scope) in ([("concurrent.futures", c)] for c in _EXECUTORS)
        if not (isinstance(expr, ast.Attribute) and expr.attr in _EXECUTORS):
            return False
        base = expr.value
        if isinstance(base, ast.Name):
            return self._lookup(base.id, scope) in ([("concurrent.futures", None)], [("concurrent", "futures")])
        return (isinstance(base, ast.Attribute) and base.attr == "futures" and isinstance(base.value, ast.Name)
                and self._lookup(base.value.id, scope) == [("concurrent", None)])


#: The executors of ``concurrent.futures`` whose ``submit(f, a)`` calls ``f(a)`` (:meth:`_Calls.hands_on`).
_EXECUTORS = ("ThreadPoolExecutor", "ProcessPoolExecutor")


def _positional(call: ast.Call) -> list[ast.AST | None]:
    """A call's positional arguments, with ``*(a, b)`` / ``*[a, b]`` written out; ``None`` stands for the arguments
    after any other ``*x``, whose places FI cannot tell."""
    out: list[ast.AST | None] = []
    for a in call.args:
        if isinstance(a, ast.Starred) and isinstance(a.value, (ast.List, ast.Tuple)):
            out.extend(a.value.elts)
        elif isinstance(a, ast.Starred):
            return [*out, None]
        else:
            out.append(a)
    return out


def _provenance(trees: dict[str, ast.Module]) -> Provenance:
    """Which function parameters FI's cell surely reaches in the code (``{script: parsed tree}``), whatever they are called.

    FI hands the code its cell in two ways only: as the first parameter of the trial contract's entry points (``ENTRIES``)
    and in its per-cell record (``entry["cell"]``: the field FI writes the cell under, so a dict the code builds with a
    ``cell`` key is taken for it too). The cell is followed from there through assignments, loops over it, copies (``dict(c)``,
    ``c.copy()``, ``dict(c, k=v)``, ``{**c, ..}``; :class:`_Flow`) and calls across the files, to a fixed point. A call reaches the function
    :class:`_Calls` resolves it to for certain, with its positional and keyword arguments: ``f(..)``, ``mod.f(..)``,
    ``obj.f(..)`` (less the receiver, :meth:`_Calls.receiver`), a class ``Cls(..)`` as its ``__init__`` (less the receiver),
    and ``functools.partial(f, ..)`` / an executor's ``pool.submit(f, ..)`` (:meth:`_Calls.hands_on`) as ``f(..)``;
    ``f(*(cell,))`` as ``f(cell)``. A call that is not resolved for certain (a function called by a string or a name
    bound more than once, ``map(f, [cell])``, a thread's ``target``) reaches nothing: a parameter holds the cell only
    when FI has followed it there, never because of what it is called. A call whose function returns the cell, or a list of
    cells, holds it again (``cell = checked(cell)``). A key a copy adds is the code's own on a parameter
    only when every call that hands that parameter the cell adds it."""
    calls = _Calls(trees)
    writes = _written(trees)
    so_far = Provenance({}, {}, {}, writes)
    for _round in range(64):
        offered: dict[tuple[str, int, int, str], Held] = {}
        gives: dict[int, Held] = {}  # what a function returns, by the id of its node
        reached: dict[int, list[ast.AST]] = {}  # the functions a call surely reaches, by the id of the call's node
        for script, tree in trees.items():
            flow = _Flow(tree, script, so_far)
            for scope in flow.scopes:
                nodes = _own_nodes(scope)

                def alias(func: ast.AST) -> ast.AST:
                    """``f`` of ``f = helper`` (the scope binds ``f`` exactly once, by that assignment): ``helper``."""
                    if isinstance(func, ast.Name) and func.id not in calls.top.get(script, set()):
                        got = _assignments_of(func.id, nodes)
                        if (got and len(got) == 1 and isinstance(got[0], (ast.Name, ast.Attribute))
                                and len(calls.bindings(scope, func.id)) == 1):
                            return got[0]
                    return func

                for call in nodes:
                    if isinstance(call, ast.Return) and id(call.value) in flow.held:
                        gives[id(scope)] = _join(gives.get(id(scope)), flow.held[id(call.value)])  # type: ignore[assignment]
                    if not isinstance(call, ast.Call):
                        continue
                    node = call
                    at = f"line {getattr(call, 'lineno', 0)} of `{script}`, in `{getattr(scope, 'name', 'the module')}`"
                    on = calls.hands_on(call.func, scope)
                    if on and call.args and _callee(call.args[0]):
                        call = ast.Call(func=call.args[0], args=list(call.args[1:]), keywords=list(call.keywords))
                    call = ast.Call(func=alias(call.func), args=call.args, keywords=call.keywords)
                    sure = calls.reached(script, call.func, scope)
                    if not on:  # ``functools.partial(f, ..)`` gives back no result of ``f``
                        reached[id(node)] = [fn for _s, fn, _ctor in sure]
                    for where, fn, ctor in sure or calls.dispatched(call.func, scope):
                        params = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]  # type: ignore[attr-defined]
                        if calls.receiver(call.func, fn, ctor, scope):
                            params = params[1:]
                        handed = [(p, arg) for p, arg in zip(params, _positional(call)) if arg is not None]
                        handed += [(k.arg, k.value) for k in call.keywords if k.arg]
                        for p, arg in handed:
                            if got := flow.cell(arg):
                                key = (*_where(where, fn), p)
                                offered[key] = _join(offered.get(key), got)  # type: ignore[assignment]
                                so_far.via.setdefault(key, f"FI's setting is handed on to it by the call at {at}" if sure
                                                      else f"FI's setting is handed by the call at {at} to a function the code keeps in a table or "
                                                           "passes on, and it is one of those")
        returned = {c: got for c, fns in reached.items() for fn in fns if (got := gives.get(id(fn)))}
        if offered == so_far.holders and returned == so_far.returned:
            return so_far
        so_far = Provenance(offered, so_far.via, returned, writes)
    # not settled: no key counts as the code's own on a parameter
    return Provenance({p: replace(h, own=frozenset()) for p, h in so_far.holders.items()}, so_far.via,
                      {c: replace(h, own=frozenset()) for c, h in so_far.returned.items()}, writes)


@dataclass(frozen=True)
class Held:
    """What a name or an expression holds at one place of the code: FI's cell or a copy of it, or with ``many`` a list of
    them. ``own``: the keys the code gave it itself on every way there (``dict(cell, extra=1)``, ``clone["extra"] = 1``);
    a read of one of those is answered by the code. ``mixed``: the code also gave it keys FI cannot name; ``backed``: it gave them
    under the cell, as defaults (``{**DEFAULTS, **cell}``)."""

    own: frozenset[str] = frozenset()
    many: bool = False
    mixed: bool = False
    backed: bool = False


def _join(a: Held | None, b: Held | None) -> Held | None:
    """What a place holds that is reached with ``a`` and with ``b``: the cell when either is, with the keys both have."""
    return Held(a.own & b.own, a.many and b.many, a.mixed or b.mixed, a.backed or b.backed) if a and b else a or b


#: What each name holds at one place (a name that is not there holds something else); an ``int`` stands for a nested
#: function that exists there. ``None`` in place of a whole one: the place is not reached.
_Env = dict[Any, Held]


def _merge(*envs: _Env | None) -> _Env | None:
    """What the names hold where several ways meet."""
    out: _Env | None = None
    for env in envs:
        if env is not None:
            out = dict(env) if out is None else {k: _join(out.get(k), env.get(k)) for k in (*out, *env)}  # type: ignore[misc]
    return out


class _Flow:
    """What every expression of one script holds of FI's cell (``held``, by the id of its node).

    The code is walked the way it runs, with what each name holds at that place: an assignment, a loop, ``with`` or
    ``except`` target, an import, a ``def`` and a ``del`` each bind a name anew, so a name holds the cell only where a
    binding that can reach the place gives it the cell. Both branches of an ``if`` meet after it; a loop is walked until
    nothing changes, with its ``break`` and ``continue``; an ``except`` is reached from every statement of its ``try``. A
    nested function or a lambda sees what a name holds where it is defined and every later binding of it. ``scopes``: the
    module and its functions and lambdas.

    ``provenance``: where FI's cell enters each function (:func:`_provenance`). Without one, the name rule of the repair guard
    (:func:`_setting_assigns`): a parameter, a loop variable or a name of the module that is called ``cell`` / ``setting`` /
    ``settings`` holds a setting."""

    def __init__(self, tree: ast.Module, script: str, provenance: Provenance | None) -> None:
        self.held: dict[int, Held] = {}
        self.scopes: list[ast.AST] = []
        self._script, self._provenance, self._tree = script, provenance, tree
        self._parent = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        self._sees: dict[int, _Env] = {}  # per nested function: what the names around it may hold when it runs
        self._tries: list[list[_Env | None]] = []
        self._loops: list[tuple[list[_Env], list[_Env]]] = []  # what its breaks and its continues leave with
        todo: list[tuple[ast.AST, _Env]] = [(tree, dict.fromkeys(SETTING_NAMES, Held()) if provenance is None else {})]
        while todo:
            scope, env = todo.pop()
            self.scopes.append(scope)
            if isinstance(scope, ast.Lambda):
                self._expr(scope.body, env)
            else:
                self._block(scope.body, env)  # type: ignore[attr-defined]
            todo += [(n, self._at_start(n, scope)) for n in _own_nodes(scope) if isinstance(n, _FUNCTIONS)]

    def cell(self, node: ast.AST | None) -> Held | None:
        """What ``node`` holds when that is the cell or a copy of it (not a list of them)."""
        got = self.held.get(id(node))
        return got if got and not got.many else None

    def _at_start(self, fn: ast.AST, outer: ast.AST) -> _Env:
        """What the names of ``fn`` (defined in ``outer``) hold when it starts: the names around it that it does not bind
        itself (a function at the top of the module does not see the module's, a lambda there does), and its parameters."""
        mine = _locals(fn)
        sees = self._sees.get(id(fn), {}) if isinstance(fn, ast.Lambda) or outer is not self._tree else {}
        env: _Env = {n: v for n, v in sees.items() if n not in mine}
        if isinstance(fn, ast.Lambda):
            return env | _given_settings(fn, outer, self, self._parent)
        args = _params(fn)
        env |= _given_settings(fn, outer, self, self._parent)
        for a in args:
            if self._provenance is None and a in SETTING_NAMES:
                env[a] = Held()
            elif self._provenance is not None and (*_where(self._script, fn), a) in self._provenance.holders:
                env[a] = self._provenance.holders[(*_where(self._script, fn), a)]
        if fn.name in ENTRIES and args:  # type: ignore[attr-defined]
            env[args[0]] = Held()
        return env

    # ---- bindings ----------------------------------------------------------------------------------------------------------

    def _bind(self, name: str, value: Held | None, env: _Env) -> None:
        if self._provenance is None and not value and name in SETTING_NAMES:
            return  # the name rule: what is called a setting stays one (``settings = normalised(settings)``)
        env.pop(name, None)
        if value:
            env[name] = value
            for fn in [k for k in env if isinstance(k, int)]:
                self._sees[fn][name] = _join(self._sees[fn].get(name), value)  # type: ignore[assignment]

    def _store(self, target: ast.AST, value: Held | None, env: _Env, source: ast.AST | None = None) -> None:
        """Bind ``target`` to something that holds ``value``, the expression ``source`` when there is one (``given, cell =
        set(cell), {**DEFAULTS, **cell}`` is taken item by item; of any other tuple, FI does not say which item is the
        cell)."""
        if isinstance(target, ast.Name):
            self._bind(target.id, value, env)
        elif isinstance(target, (ast.Tuple, ast.List)):
            items: list[Any] = getattr(source, "elts", [])
            for i, t in enumerate(target.elts):
                item = items[i] if len(items) == len(target.elts) else None
                self._store(t, self.held.get(id(item)), env, item)
        elif isinstance(target, ast.Starred):
            self._store(target.value, None, env)
        else:
            self._expr(target, env)
            if isinstance(target, ast.Subscript) and isinstance(target.ctx, ast.Store):  # ``clone["extra"] = 1``
                self._give(target.value, [(target.slice, None)], env)

    def _give(self, base: ast.AST, items: list[tuple[ast.AST | None, ast.AST | None]], env: _Env) -> None:
        """Give the copy of the cell that the name ``base`` holds more ``items`` (:meth:`_with`)."""
        if isinstance(base, ast.Name) and (held := env.get(base.id)) and not held.many:
            self._bind(base.id, self._with(held, items), env)

    def _with(self, held: Held, items: Any) -> Held:
        """``held`` with more ``items``, each ``(key, value)``, or ``(None, a mapping)`` whose items are all given to it."""
        for key, value in items:
            if key is None and isinstance(value, ast.Dict):
                held = self._with(held, zip(value.keys, value.values))
            elif key is None and (got := self.cell(value)):
                held = Held(held.own | got.own, False, got.mixed, held.mixed or held.backed or got.backed)
            elif (name := _const_str(key)) is not None:
                held = replace(held, own=held.own | {name})
            else:
                held = replace(held, mixed=True)
        return held

    def _together(self, items: list[tuple[ast.AST | None, ast.AST | None]]) -> Held | None:
        """What a dict made of ``items`` (:meth:`_with`) holds: a copy of the cell when one of them is the cell."""
        return self._with(Held(), items) if any(k is None and self.cell(v) for k, v in items) else None

    def _define(self, fn: ast.AST, env: _Env) -> None:
        for x in (*getattr(fn, "decorator_list", []), *fn.args.defaults, *fn.args.kw_defaults):  # type: ignore[attr-defined]
            self._expr(x, env)
        self._sees[id(fn)] = _merge(self._sees.get(id(fn), {}), {k: v for k, v in env.items() if isinstance(k, str)}) or {}
        env[id(fn)] = Held()

    # ---- statements --------------------------------------------------------------------------------------------------------

    def _block(self, body: list[ast.stmt], env: _Env | None) -> _Env | None:
        for stmt in body:
            for seen in self._tries:
                seen.append(env)
            if env is None:
                return None
            env = self._stmt(stmt, dict(env))
        for seen in self._tries:
            seen.append(env)
        return env

    def _stmt(self, s: ast.stmt, env: _Env) -> _Env | None:
        """Walk one statement: what the names hold after it, or ``None`` when nothing follows it."""
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._define(s, env)
            self._bind(s.name, None, env)
        elif isinstance(s, ast.ClassDef):
            for x in (*s.decorator_list, *s.bases, *s.keywords):
                self._expr(x, env)
            inside = self._block(s.body, env) or {}
            env.update({k: v for k, v in inside.items() if isinstance(k, int)})
            self._bind(s.name, None, env)
        elif isinstance(s, (ast.Assign, ast.AnnAssign)):
            if s.value is not None:
                value = self._expr(s.value, env)
                for target in s.targets if isinstance(s, ast.Assign) else [s.target]:
                    self._store(target, value, env, s.value)
        elif isinstance(s, ast.AugAssign):
            value = self._expr(s.value, env)
            if isinstance(s.op, ast.BitOr):  # ``clone |= {"extra": 1}``
                self._give(s.target, [(None, s.value)], env)
            elif isinstance(s.target, ast.Name):  # ``rows += [dict(cell)]``
                self._bind(s.target.id, _join(env.get(s.target.id), value), env)
            else:
                self._expr(s.target, env)
        elif isinstance(s, ast.If):
            self._expr(s.test, env)
            return _merge(self._block(s.body, env), self._block(s.orelse, env))
        elif isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
            return self._loop(s, env)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            for item in s.items:
                self._expr(item.context_expr, env)
                if item.optional_vars is not None:
                    self._store(item.optional_vars, None, env)
            if any("suppress" in _text(item.context_expr) for item in s.items):
                return self._tried(s.body, env)[1]
            return self._block(s.body, env)
        elif isinstance(s, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            return self._try(s, env)  # type: ignore[arg-type]
        elif isinstance(s, ast.Match):
            self._expr(s.subject, env)
            ends: list[_Env | None] = [env]
            for case in s.cases:
                e = dict(env)
                for n in ast.walk(case.pattern):
                    name = n.rest if isinstance(n, ast.MatchMapping) else getattr(n, "name", None)
                    if name:
                        self._bind(name, None, e)
                self._expr(case.guard, e)
                ends.append(self._block(case.body, e))
            return _merge(*ends)
        elif isinstance(s, (ast.Import, ast.ImportFrom)):
            for a in s.names:
                self._bind(a.asname or a.name.split(".")[0], None, env)
        elif isinstance(s, ast.Delete):
            for target in s.targets:
                self._store(target, None, env)
        elif isinstance(s, (ast.Break, ast.Continue)):
            if self._loops:
                self._loops[-1][isinstance(s, ast.Continue)].append(env)
            return None
        else:
            for child in ast.iter_child_nodes(s):
                self._expr(child, env)
            if isinstance(s, (ast.Return, ast.Raise)):
                return None
        return env

    def _loop(self, s: Any, env: _Env) -> _Env | None:
        while True:
            self._loops.append(([], []))
            e = dict(env)
            walked = self._expr(s.test if isinstance(s, ast.While) else s.iter, e)
            over = dict(e)
            if not isinstance(s, ast.While):
                self._walk(s.target, walked, e)
            end = self._block(s.body, e)
            breaks, continues = self._loops.pop()
            again = _merge(env, end, *continues)
            if again == env:
                return _merge(self._block(s.orelse, over), *breaks)
            env = again  # type: ignore[assignment]

    def _walk(self, target: ast.AST, walked: Held | None, env: _Env) -> None:
        """Bind a loop's ``target`` to one item of what it walks."""
        by_name = self._provenance is None and isinstance(target, ast.Name) and target.id in SETTING_NAMES
        self._store(target, Held() if by_name else replace(walked, many=False) if walked and walked.many else None, env)

    def _tried(self, body: list[ast.stmt], env: _Env) -> tuple[_Env | None, _Env | None]:
        """What the names hold after ``body``, and what they may hold where an error in it is taken."""
        self._tries.append([env])
        end = self._block(body, env)
        return end, _merge(*self._tries.pop())

    def _try(self, s: ast.Try, env: _Env) -> _Env | None:
        end, seen = self._tried(s.body, env)
        ends = [self._block(s.orelse, end)]
        for h in s.handlers:
            e = dict(seen or {})
            self._expr(h.type, e)
            if h.name:
                self._bind(h.name, None, e)
            ends.append(self._block(h.body, e))
        after = _merge(*ends)
        if s.finalbody:  # also reached by an error nothing takes, and by a return
            before = _merge(seen, *ends) or {}
            left = self._block(s.finalbody, before)
            if after is None or left is None:
                return None
            # walked once (twice would double with each one inside another): a name it uses is as it left it
            used = {n.id for x in s.finalbody for n in ast.walk(x) if isinstance(n, ast.Name)}
            used |= {k for k in (*before, *left) if before.get(k) != left.get(k)}
            after = {k: v for k, v in after.items() if k not in used} | {k: v for k, v in left.items() if k in used}
        return after

    # ---- expressions -------------------------------------------------------------------------------------------------------

    def _expr(self, node: ast.AST | None, env: _Env) -> Held | None:
        if node is None:
            return None
        value = self._value(node, env)
        if value:
            self.held[id(node)] = _join(self.held.get(id(node)), value)  # type: ignore[assignment]
        return value

    def _value(self, node: ast.AST, env: _Env) -> Held | None:
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.Lambda):
            self._define(node, env)
            return None
        if isinstance(node, ast.NamedExpr):
            value = self._expr(node.value, env)
            self._store(node.target, value, env)
            return value
        if isinstance(node, _COMPREHENSIONS):  # its variables are its own
            e = {k: v for k, v in env.items() if isinstance(k, str)}
            for g in node.generators:
                self._walk(g.target, self._expr(g.iter, e), e)
                for test in g.ifs:
                    self._expr(test, e)
            if not isinstance(node, ast.DictComp):
                self._expr(node.elt, e)
                return self._list_of([node.elt])
            self._expr(node.key, e)
            self._expr(node.value, e)
            walked, key = node.generators[0], getattr(node.key, "id", "")
            items, item = walked.iter.func if isinstance(walked.iter, ast.Call) else None, _unwrap(node.value)
            if (isinstance(items, ast.Attribute) and items.attr == "items" and isinstance(walked.target, ast.Tuple)
                    and _is_name(walked.target.elts[0], key)):  # ``{k: float(v) for k, v in cell.items()}``: a copy of the cell
                return self.cell(items.value)
            if isinstance(item, ast.Subscript) and _is_name(item.slice, key):  # ``{k: cell[k] for k in NAMES}``: a part of it
                return self.cell(item.value)
            return None
        if isinstance(node, (ast.IfExp, ast.BoolOp)):  # ``dict(given) if given else cell``, ``given or cell``
            if isinstance(node, ast.IfExp):
                self._expr(node.test, env)
                out, ends, ways = None, [], [node.body, node.orelse]
            else:
                out, ends, ways = self._expr(node.values[0], env), [dict(env)], node.values[1:]
            for x in ways:  # a side that may not run: what it binds (``:=``) is bound on that way only
                e = dict(env if isinstance(node, ast.IfExp) else ends[-1])
                out = _join(out, self._expr(x, e))
                ends.append(e)
            after = _merge(*ends) or {}
            env.clear()
            env.update(after)
            return out
        for child in ast.iter_child_nodes(node):
            self._expr(child, env)
        if _is_record_get(node):
            return Held()
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return self._list_of(node.elts)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            return self._cells(node.value)
        if isinstance(node, ast.Dict):  # ``{**cell, "k": v}``
            return self._together([*zip(node.keys, node.values)])
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):  # ``DEFAULTS | cell``
            return self._together([(None, node.left), (None, node.right)])
        if self._provenance is not None and id(node) in self._provenance.returned:
            return self._provenance.returned[id(node)]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            base = node.func.value
            if node.func.attr in ("copy", "deepcopy"):  # ``cell.copy()``, ``copy.deepcopy(cell)``
                return self.held.get(id(node.args[0] if node.args else base))
            if node.func.attr == "update":  # ``clone.update(extra=1)``
                self._give(base, [*((None, a) for a in node.args), *_keywords(node)], env)
            if node.func.attr in ("append", "add") and isinstance(base, ast.Name) and (added := self._list_of(node.args)):
                self._bind(base.id, _join(env.get(base.id), added), env)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "dict":  # ``dict(cell, k=v)``, ``dict(DEFAULTS, **cell)``
                return self._together([*((None, a) for a in node.args), *_keywords(node)])
            if node.func.id in ("sorted", "list", "tuple", "reversed", "set") and len(node.args) == 1:
                return self._cells(node.args[0])
            if node.func.id in ("copy", "deepcopy") and node.args:
                return self.held.get(id(node.args[0]))
        return None

    def _cells(self, node: ast.AST) -> Held | None:
        """What ``node`` holds when that is a list of cells."""
        got = self.held.get(id(node))
        return got if got and got.many else None

    def _list_of(self, items: list[Any]) -> Held | None:
        """What a list with these ``items`` holds."""
        out: Held | None = None
        for x in items:
            got = self._cells(x.value) if isinstance(x, ast.Starred) else self.cell(x)
            out = _join(out, replace(got, many=True) if got else None)
        return out


def _keywords(call: ast.Call) -> list[tuple[ast.AST | None, ast.AST | None]]:
    """A call's keyword arguments as the items of a dict, ``(None, x)`` for ``**x``."""
    return [(ast.Constant(k.arg) if k.arg else None, k.value) for k in call.keywords]


def _own_nodes(scope: ast.AST) -> list[ast.AST]:
    """The nodes of ``scope`` that are not inside a nested function or lambda (those have their own scope)."""
    found: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        found.append(node)
        if isinstance(node, _FUNCTIONS):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return found


_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)


def _assignments_of(name: str, nodes: list[ast.AST]) -> list[ast.AST] | None:
    """The values ``name`` is assigned in ``nodes``, or ``None`` when it is also bound or changed some other way (``+=``, a
    loop variable, ``:=``, ``global``, a tuple target, a ``with`` / ``import`` name)."""
    values: list[ast.AST] = []
    for node in nodes:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            if node.value is not None:  # ``cells: list[dict] = []`` binds like ``cells = []``; ``cells: list`` binds nothing
                values.append(node.value)
            continue
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            if len(node.targets) != 1:
                return None
            values.append(node.value)
        elif (isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor, ast.comprehension, ast.NamedExpr))
              and any(isinstance(t, ast.Name) and t.id == name for t in ast.walk(node.target))):
            return None
        elif isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
            return None
        elif isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
                                                   for t in node.targets for n in ast.walk(t)):
            return None  # a tuple target
        elif isinstance(node, (ast.With, ast.AsyncWith)) and any(
                o.optional_vars is not None and any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(o.optional_vars))
                for o in node.items):
            return None
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name) == name for a in node.names):
            return None
    return values


def _binding_index(scope: ast.AST) -> dict[str, list[ast.AST]]:
    """Every place that binds each name of ``scope``, as Python scopes names: a parameter, an assignment (plain, augmented,
    annotated with a value, a tuple target, ``:=``), a ``del``, a ``for`` / ``with`` / ``except`` / ``match`` target, an
    import, a ``def`` or ``class`` of that name, and a store in a nested function that writes the name back (``nonlocal``
    in a function, ``global`` in a module). A comprehension's own variable is not the scope's. A name bound once has one."""
    out: dict[str, list[ast.AST]] = {}

    def add(name: str | None, node: ast.AST) -> None:
        if name:
            out.setdefault(name, []).append(node)

    if isinstance(scope, _FUNCTIONS):
        for a in (*scope.args.posonlyargs, *scope.args.args, *scope.args.kwonlyargs,
                  *(x for x in (scope.args.vararg, scope.args.kwarg) if x is not None)):
            add(a.arg, a)
    nodes = _own_nodes(scope)
    looped = {id(n) for c in nodes if isinstance(c, ast.comprehension) for n in ast.walk(c.target)}
    for node in nodes:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)) and id(node) not in looped:
                add(node.id, node)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            add(node.name, node)
        elif isinstance(node, ast.MatchMapping):
            add(node.rest, node)
        elif isinstance(node, ast.Import):
            for a in node.names:
                add(a.asname or a.name.split(".")[0], node)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                add(a.asname or a.name, node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            add(node.name, node)
    back = ast.Global if isinstance(scope, ast.Module) else ast.Nonlocal
    for fn in ast.walk(scope):
        if fn is scope or not isinstance(fn, _FUNCTIONS):
            continue
        inner = _own_nodes(fn)
        declared = {n for x in inner if isinstance(x, back) for n in x.names}
        for n in inner if declared else []:
            if isinstance(n, ast.Name) and n.id in declared and isinstance(n.ctx, (ast.Store, ast.Del)):
                add(n.id, n)
    return out


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def reads(source: str, script: str, provenance: Provenance | None = None) -> list[Read]:
    """Every read of a setting by a literal name in ``source`` (see the module docstring): a read of FI's cell, followed
    from where FI hands it to the code (:func:`_provenance`; ``provenance``: the one of the code this script is part of,
    by default of this script alone). Never raises: a script that does not parse has none to report (it fails on its
    own)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    provenance = provenance if provenance is not None else _provenance({script: tree})
    return [r for r, _nodes in _reads_of(tree, script, provenance)]


def _guards(tree: ast.Module) -> tuple[set[str], set[int]]:
    """What lets ``x["k"]`` pass without an error when ``k`` is not there: the names tested with ``in`` anywhere in the
    script, and the (ids of the) subscripts inside a ``try`` or ``suppress`` that takes the error."""
    def takes(node: ast.AST | None) -> bool:
        return node is None or any(n in {"KeyError", "LookupError", "Exception", "BaseException"} for n in (
            x.id if isinstance(x, ast.Name) else x.attr if isinstance(x, ast.Attribute) else "" for x in ast.walk(node)))

    tested: set[str] = set()
    caught: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)) \
                and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
            tested.add(node.left.value)
        body: list[ast.stmt] = []
        if isinstance(node, ast.Try) and any(takes(h.type) for h in node.handlers):
            body = node.body
        elif isinstance(node, (ast.With, ast.AsyncWith)) and any(
                isinstance(i.context_expr, ast.Call) and "suppress" in ast.dump(i.context_expr.func)
                and any(takes(a) for a in i.context_expr.args) for i in node.items):
            body = node.body
        caught |= {id(n) for stmt in body for n in ast.walk(stmt) if isinstance(n, ast.Subscript)}
    return tested, caught


def _origin(scope: ast.AST, base: ast.AST | None, script: str, provenance: Provenance) -> str:
    """What makes FI take the dict a read is made on (``base``, in ``scope``) for the study's own setting: the trace FI
    followed from where it hands the setting to the code, said in words for the coding agent and the run log."""
    if base is None:
        return ""
    if _is_record_get(base):
        return "it is the `cell` field of an entry of FI's record of the trials (the field FI writes each setting under)"
    if not isinstance(base, ast.Name):
        return "it is a copy of FI's setting"
    label = getattr(scope, "name", "") or "the module"
    if isinstance(scope, _FUNCTIONS) and base.id in _params(scope):
        args = _params(scope)
        if getattr(scope, "name", "") in ENTRIES and args and base.id == args[0]:
            return f"`{base.id}` is the setting FI hands `{scope.name}`, as the first argument of every trial"
        how = provenance.via.get((*_where(script, scope), base.id))
        if how:
            return f"`{base.id}` of `{label}`: {how}"
    return f"`{base.id}` in `{label}` is FI's setting or a copy of it (assigned from it, or a closure over it)"


def _reads_of(tree: ast.Module, script: str, provenance: Provenance) -> list[tuple[Read, frozenset[int]]]:
    """:func:`reads` of a parsed script, each read with the ids of the nodes it is made of."""
    found: dict[int, tuple[ast.AST, str, ast.AST | None]] = {}
    origins: dict[int, str] = {}
    mixed: set[int] = set()
    backed: set[int] = set()
    tested, caught = _guards(tree)
    flow = _Flow(tree, script, provenance)
    for scope in flow.scopes:
        for node in _own_nodes(scope):
            hit = _read_of(node, flow)
            if hit is not None and hit[0] not in RECORD_FIELDS:
                base = node.value if isinstance(node, ast.Subscript) else node.func.value  # type: ignore[attr-defined]
                found[id(node)] = (node, hit[0], hit[1])
                origins[id(node)] = _origin(scope, base, script, provenance)
                held = flow.cell(base) or Held()
                mixed |= {id(node)} if held.mixed else set()
                backed |= {id(node)} if held.backed else set()
    # A chain of fallbacks is one read: the default of one is another read, and ``a or b`` joins both, as does ``x["a"] if
    # "a" in x else x["b"]``, where the side that runs when the name is there reads it.
    parent: dict[int, int] = {i: i for i in found}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (node, _key, default) in list(found.items()):
        if default is not None and id(default) in found:
            parent[root(i)] = root(id(default))
    for node in ast.walk(tree):
        ids: list[int] = []
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            ids = [id(v) for v in node.values if id(v) in found]
        elif isinstance(node, ast.IfExp) and isinstance(node.test, ast.Compare) and isinstance(node.test.ops[0], (ast.In, ast.NotIn)):
            there, other_ = (node.body, node.orelse) if isinstance(node.test.ops[0], ast.In) else (node.orelse, node.body)
            ids = [i for i in map(id, map(_unwrap, (there, other_))) if i in found]
            ids = ids if len(ids) == 2 and found[ids[0]][1] == _const_str(node.test.left) else []
        for other in ids[1:]:
            parent[root(other)] = root(ids[0])
    groups: dict[int, list[int]] = {}
    for i in found:
        groups.setdefault(root(i), []).append(i)
    out: list[tuple[Read, frozenset[int]]] = []
    for members in groups.values():
        members.sort(key=lambda i: (getattr(found[i][0], "lineno", 0), getattr(found[i][0], "col_offset", 0)))
        keys = tuple(dict.fromkeys(found[i][1] for i in members))
        last_default = next((found[i][2] for i in reversed(members) if found[i][2] is not None
                             and id(found[i][2]) not in found), None)
        quiet = bool(set(keys) & tested or backed.intersection(members)) or not all(
            isinstance(found[i][0], ast.Subscript) and i not in caught for i in members)
        if mixed.intersection(members) and (not quiet or set(keys) & provenance.writes):
            continue  # the name may be one of the keys the code added
        first = found[members[0]][0]
        out.append((Read(script=script, line=int(getattr(first, "lineno", 0)), keys=keys, default=_text(last_default),
                         fallback=last_default is not None or bool(backed.intersection(members)), origin=origins.get(members[0], ""),
                         quiet=quiet),
                    frozenset(members)))
    return sorted(out, key=lambda r: (r[0].line, r[0].keys))


def _case_keys(value: Any, into: set[str]) -> None:
    """Every key of every ``case`` / ``cases`` the plan's checks give, at any depth."""
    if isinstance(value, dict):
        for k, v in value.items():
            if str(k) in ("case", "cases"):
                cases = v if isinstance(v, list) else [v]
                for c in cases:
                    if isinstance(c, dict):
                        into.update(str(n) for n in c)
            _case_keys(v, into)
    elif isinstance(value, list):
        for v in value:
            _case_keys(v, into)


def supplied_names(protocol: dict[str, Any] | None, design: dict[str, Any] | None = None) -> tuple[list[str], set[str]]:
    """``(the study's axes, every name a setting may have)``: the axes (the grid's, and what each run compares inside it,
    which every run's cell carries as a list), the settings the plan fixes, and the keys of the cases its checks run at."""
    from . import in_run as _in_run
    from . import oracle_forms as _forms

    protocol = protocol if isinstance(protocol, dict) else {}
    block = protocol.get("optimisation")
    if isinstance(block, dict):
        # A search for the best design: the names are those its cells are built from (core/optimise_search.py), the
        # block's own grid, fixed conditions, search settings, sub-studies and design variables; not the protocol's top level.
        axes, allowed = _search.supplied_names(block)
        allowed = set(allowed) | (set(IN_RUN_RECORD_FIELDS) if _search.in_each_run(block) else set())
        _case_keys(protocol, allowed)
        return axes, allowed
    grid = protocol.get("grid") if isinstance(protocol.get("grid"), dict) else {}
    inside = _in_run.of_study(protocol) or {}
    axes = [str(k) for k in grid] + [str(k) for k in inside if str(k) not in grid]
    allowed = set(axes) | (set(IN_RUN_RECORD_FIELDS) if inside else set())
    allowed.update(_forms.fixed_settings_of_design({**(design or {}), "protocol": protocol}))
    _case_keys(protocol, allowed)
    return axes, allowed


def _tokens(name: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()) if len(t) >= 3}


def _alike(key: str, supplied: list[str] | set[str]) -> bool:
    """Whether ``key`` is spelt like a supplied name: one contains the other, or they differ by a letter or two. Sharing a
    word is not enough (``baseline_rate`` and ``rate`` are two quantities)."""
    low = key.lower()
    pool = sorted(supplied)
    return (any((len(s) >= 3 and s.lower() in low) or (len(low) >= 3 and low in s.lower()) for s in pool)
            or bool(difflib.get_close_matches(key, pool, n=1, cutoff=0.75)))


def _near(key: str, supplied: list[str] | set[str]) -> list[str]:
    """The supplied names that look like ``key``: one contains the other, they share a word of three letters or more
    (``rate`` and ``rate_hz``), or they are spelt alike."""
    low = key.lower()
    pool = sorted(supplied)
    contained = [s for s in pool if (len(s) >= 3 and s.lower() in low) or (len(low) >= 3 and low in s.lower())]
    shared = [s for s in pool if _tokens(s) & _tokens(key)]
    close = difflib.get_close_matches(key, pool, n=2, cutoff=0.75)
    return list(dict.fromkeys([*contained, *shared, *close]))


#: A name that says it counts trials or runs (``N_TRIALS``, ``num_runs``, ``TRIALS_PER_SETTING``). Replicates, repeats and
#: repetitions are what an analysis counts for its own resampling or seeds, so they are not read as the protocol's count.
_COUNT_NAME = re.compile(r"^(?:(?:n|num|number)_?(?:of_)?)?(?:trials|runs)(?:_per_(?:setting|cell|condition))?$", re.IGNORECASE)


_RUNNER_WORDS = ("run_trial", "run_cell", "simulate")
_RUNNER_KEYWORDS = frozenset({"runs_per_setting", "n_trials", "num_trials", "trials", "n_runs", "num_runs", "runs"})


def _mentions(node: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node))


def _is_length(node: ast.AST) -> bool:
    """``len(x)``, ``x.shape[0]``, ``x.size``: the number of items something holds."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
        return True
    if isinstance(node, ast.Attribute) and node.attr in ("size", "shape"):
        return True
    return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape"


def _mentions_trial_source(node: ast.AST) -> bool:
    """Whether a node's text mentions FI_TRIALS, trials.json, ledger, or calls load_trials/read_trials."""
    # Check via unparsed text for all keywords (handles string constants like environ["FI_TRIALS"])
    text = ast.unparse(node)
    if any(kw in text for kw in ["FI_TRIALS", "trials.json", "ledger"]):
        return True

    # Check for function calls with load_trials or read_trials in the name
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            func_name = ""
            if isinstance(n.func, ast.Name):
                func_name = n.func.id
            elif isinstance(n.func, ast.Attribute):
                func_name = n.func.attr
            if any(kw in func_name.lower() for kw in ["load_trials", "read_trials"]):
                return True

    return False


def _is_trial_records_length(node: ast.AST, tree: ast.Module) -> bool:
    """Whether a length expression measures the trial records (not a resample or seed count).

    Returns True for len(X), X.shape[0], X.size, X.shape when X satisfies:
    (a) X is a name containing one of: trials, trial, records, record, rows, results, runs (whole word, case-insensitive)
    (b) X is a name assigned from an expression mentioning FI_TRIALS, trials.json, ledger, load_trials, or read_trials,
        OR assigned inside a function whose name or parameters contain trial-related keywords
    (c) The expression itself mentions FI_TRIALS
    """
    if not _is_length(node):
        return False

    # Extract the variable being measured
    var_node = None
    var_name = None

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len" and node.args:
        var_node = node.args[0]
    elif isinstance(node, ast.Attribute) and node.attr in ("size", "shape"):
        var_node = node.value
    elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
        var_node = node.value.value

    if var_node is None:
        return False

    # Extract variable name if it's a simple Name node
    if isinstance(var_node, ast.Name):
        var_name = var_node.id

    # Check rule (a): name contains trial-related keywords
    if var_name:
        keywords = {"trials", "trial", "records", "record", "rows", "results", "runs"}
        # Convert to lowercase and split on non-alphanumeric characters
        tokens = set(re.split(r"[^a-z0-9]+", var_name.lower()))
        if tokens & keywords:
            return True

    # Check rule (c): the expression itself mentions FI_TRIALS
    if _mentions_trial_source(var_node):
        return True

    # Build set of functions related to trial records (for rule b extension)
    trial_related_funcs = set()
    func_keywords = {"trial", "trials"}
    for node_in_tree in ast.walk(tree):
        if isinstance(node_in_tree, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Check function name
            func_tokens = set(re.split(r"[^a-z0-9]+", node_in_tree.name.lower()))
            if func_tokens & func_keywords:
                trial_related_funcs.add(node_in_tree.name)
            # Check parameter names
            for arg in node_in_tree.args.args + node_in_tree.args.posonlyargs + node_in_tree.args.kwonlyargs:
                arg_tokens = set(re.split(r"[^a-z0-9]+", arg.arg.lower()))
                if arg_tokens & func_keywords:
                    trial_related_funcs.add(node_in_tree.name)

    # Check rule (b): variable assigned from expression mentioning trial-source keywords,
    # or assigned inside a trial-related function
    if var_name:
        for stmt in ast.walk(tree):
            value = None
            target_names = []

            if isinstance(stmt, ast.Assign):
                value = stmt.value
                target_names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                value = stmt.value
                if isinstance(stmt.target, ast.Name):
                    target_names = [stmt.target.id]
            else:
                continue

            if var_name not in target_names or value is None:
                continue

            # Check if directly mentions trial source
            if _mentions_trial_source(value):
                return True

            # Check if inside a trial-related function
            for func_node in ast.walk(tree):
                if isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if func_node.name in trial_related_funcs:
                        # Check if stmt is inside this function
                        for sub_stmt in ast.walk(func_node):
                            if sub_stmt is stmt:
                                return True

    return False


def _calls_runner(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else ""
            if any(w in f.lower() for w in _RUNNER_WORDS):
                return True
    return False


def _controls_trial_records(tree: ast.Module, name: str) -> bool:
    """Whether the constant ``name`` decides how many trial records are produced or expected: the bound of a loop whose body
    calls the simulation, a length of the trial records compared with it (an assertion or a check of the records received), or the count passed
    to a runner by keyword. Used only as the size of a resample, a count of seeds or an inner iteration count, it is not."""
    for n in ast.walk(tree):
        if isinstance(n, (ast.For, ast.AsyncFor)) and _mentions(n.iter, name) and any(_calls_runner(b) for b in n.body):
            return True
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)) and any(
                _mentions(g.iter, name) for g in n.generators) and _calls_runner(
                    n.elt if not isinstance(n, ast.DictComp) else ast.Tuple(elts=[n.key, n.value], ctx=ast.Load())):
            return True  # the same loop written as a comprehension
        if isinstance(n, ast.Compare):
            parts = [n.left, *n.comparators]
            if any(isinstance(p, ast.Name) and p.id == name for p in parts) and any(_is_trial_records_length(p, tree) for p in parts):
                return True
        if isinstance(n, ast.Call):
            for kw in n.keywords:
                if kw.arg and kw.arg.lower() in _RUNNER_KEYWORDS and _mentions(kw.value, name):
                    return True
    return False


def counts(source: str, script: str, planned: int) -> list[Read]:
    """The module-level whole-number literals in ``source`` that a name saying it counts trials or runs holds, other than
    ``planned``, and that the script uses to decide how many trial records are produced or expected (see
    :func:`_controls_trial_records`). Never raises: a script that does not parse has none to report."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    out: list[Read] = []
    for node in tree.body:
        targets: list[ast.expr] = []
        value: ast.AST | None = None
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if not (isinstance(value, ast.Constant) and isinstance(value.value, int) and not isinstance(value.value, bool)):
            continue
        for target in targets:
            if (isinstance(target, ast.Name) and _COUNT_NAME.match(target.id) and value.value != planned
                    and _controls_trial_records(tree, target.id)):
                out.append(Read(script=script, line=int(node.lineno), keys=(target.id,), default=str(value.value),
                                planned=planned))
    return out


def _planned_runs(protocol: dict[str, Any] | None) -> int | None:
    runs = protocol.get("runs_per_setting") if isinstance(protocol, dict) else None
    if isinstance(runs, bool) or not isinstance(runs, (int, float)) or runs != int(runs) or runs < 1:
        return None
    return int(runs)


_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_WINDOW = 60


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _distinct_words(key: str, supplied: list[str] | set[str]) -> list[str]:
    """The words of ``key`` that no supplied name has: what makes it another quantity (``baseline`` of
    ``baseline_rate``, beside ``rate``)."""
    have: set[str] = set()
    for name in supplied:
        have |= _tokens(name)
    return sorted(_tokens(key) - have)


_BREAK = re.compile(r"[;,\n()\[\]{}]|\.(?:\s|$)|\b(?:but|while|whereas|and|with|which|when|where)\b")
_BINDER = re.compile(r"(?:\b(?:of|is|are|at|to|equals|equal to|set to|fixed at)\b|=|:)\s*(?:about\s+|approximately\s+)?$")
_UNIT = re.compile(r"^\s*([A-Za-z%/][\w/%.^*-]*)\s+")
#: Words allowed between the last word of a name and the ``of`` / ``is`` / ``=`` that gives its value.
_BOUND_WORDS = 2


def _structured_value(node: Any, key: str, value: float, allowed: set[str]) -> bool:
    """Whether the plan's structured fields (the protocol, the design) hold ``key: value``: a mapping whose key is the name
    (case and punctuation ignored) and whose value is that number, or an entry that names it (``name`` / ``id``) and gives
    it as its ``value``."""
    want = re.sub(r"[^a-z0-9]", "", key.lower())

    def same(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and abs(float(x) - value) <= 1e-9 * max(1.0, abs(value))

    def walk(n: Any) -> bool:
        if isinstance(n, dict):
            for k, v in n.items():
                if re.sub(r"[^a-z0-9]", "", str(k).lower()) == want and (same(v) or (
                        isinstance(v, dict) and same(v.get("value")))):
                    return True
            label = re.sub(r"[^a-z0-9]", "", str(n.get("name") or n.get("id") or "").lower())
            if label == want and same(n.get("value")):
                return True
            return any(walk(v) for v in n.values())
        if isinstance(n, (list, tuple)):
            return any(walk(v) for v in n)
        return False

    return walk(node)


def _word_end(text: str, word: str) -> int:
    """Where the last whole-word occurrence of ``word`` in ``text`` ends (``-1`` when it is not there as a word: ``rate`` is
    not in ``accelerate``)."""
    ends = [m.end() for m in re.finditer(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text)]
    return ends[-1] if ends else -1


def _stated_as_value(low: str, words: list[str], value: float) -> bool:
    """Whether the prose states ``value`` AS the value of the thing the ``words`` name, in one short clause: ``<words> of 80``,
    ``<words> = 80``, ``<words> is 80``, or ``80 <unit> <words>``; no other number between them and no clause break
    (a comma, a semicolon, a bracket, ``with`` / ``and`` / ``but`` ...)."""
    for m in _NUMBER.finditer(low):
        n = _number(m.group(0))
        if n is None or abs(n - value) > 1e-9 * max(1.0, abs(value)):
            continue
        before = low[max(0, m.start() - _WINDOW): m.start()]
        cuts = list(_BREAK.finditer(before))
        clause = before[cuts[-1].end():] if cuts else before
        binder = _BINDER.search(clause.rstrip() + " ")
        if all(_word_end(clause, w) >= 0 for w in words) and binder and not _NUMBER.search(clause):
            # The binder must follow the name itself: at most a few words (``reference line dose of 80``) between the
            # last of its words and ``of`` / ``is`` / ``=``. "the rate is estimated from a sample of 80" binds 80 to the
            # sample, not to the rate.
            last = max(_word_end(clause, w) for w in words)
            between = clause[last:binder.start()].split()
            if len(between) <= _BOUND_WORDS:
                return True
        after = low[m.end(): m.end() + _WINDOW]
        cut = _BREAK.search(after)
        tail = after[:cut.start()] if cut else after
        unit = _UNIT.match(tail + " ")
        if unit and all(_word_end(tail[unit.end():], w) >= 0 for w in words) and not _NUMBER.search(tail) and len(tail.split()) <= 6:
            return True
    return False


def plan_defined(r: Read, allowed: set[str], plan_text: str, structured: Any = None) -> bool:
    """Whether a read with a fixed fallback is the plan's own constant: the fallback is a plain number, no name read is spelt
    like a setting of the study, and the plan states that number AS the value of that name, either (a) in a structured field
    whose key is the name (the protocol's fixed settings, constants or thresholds, an optimisation ``fixed`` block, an
    assumption given as ``key: value``) or (b) in prose, the name's distinguishing words (words the study's settings do
    not have) and the number bound in one short clause (:func:`_stated_as_value`). A number that merely stands near
    those words is not enough. Only then is the fallback the plan's constant and not a swept setting under another name."""
    if not r.fallback:
        return False
    value = _number(r.default)
    if value is None:
        return False
    low = (plan_text or "").lower()
    for key in r.keys:
        if _alike(key, allowed):
            continue
        if structured is not None and _structured_value(structured, key, value, allowed):
            return True
        words = _distinct_words(key, allowed)
        if words and low and _stated_as_value(low, words, value):
            return True
    return False


def _unwrap(node: ast.AST) -> ast.AST:
    """``float(x)`` / ``int(x)`` / ``np.float64(x)`` -> ``x`` (one level)."""
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        if name in ("float", "int", "float64", "float32", "int64", "abs"):
            return node.args[0]
    return node


def _setting_assigns(source: str) -> dict[tuple[str, str], tuple[tuple[str, ...], str, int]]:
    """``{(function, name): (the setting names it reads, the fallback, line)}`` for each ``name = setting.get(...)`` /
    ``setting["k"]`` assignment (a chain of fallbacks is one read; the fallback is its last default)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {}
    out: dict[tuple[str, str], tuple[tuple[str, ...], str, int]] = {}
    # The name rule, never a provenance: the repair guard (:func:`rejects`) is handed one file, whose helpers no call in it
    # may reach, and must judge it the same whatever else was checked before.
    flow = _Flow(tree, "", None)
    for scope in flow.scopes:
        label = getattr(scope, "name", "<module>")
        for node in sorted(_own_nodes(scope), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
                continue
            keys: list[str] = []
            cur: ast.AST | None = _unwrap(node.value)
            default = ""
            while cur is not None:
                hit = _read_of(cur, flow)
                if hit is None:
                    default = _text(cur) if keys else ""
                    break
                keys.append(hit[0])
                cur = _unwrap(hit[1]) if hit[1] is not None else None
            if keys:
                out[(label, node.targets[0].id)] = (tuple(dict.fromkeys(keys)), default, int(node.lineno))
    return out


def substituted(old_files: dict[str, str], new_files: dict[str, str], protocol: dict[str, Any] | None,
                design: dict[str, Any] | None = None) -> list[str]:
    """What a repair did that it must not: where ``old_files`` read a constant the plan itself defines (a fixed reference
    value with a fallback, :func:`plan_defined`) into a name, ``new_files`` read a setting the study sweeps into the same
    name of the same function. The plan's constant is not the swept setting; the fault is the fallback, and it is mended by
    keeping the constant (read from the plan, or defined once under its own name). One sentence each; empty when none."""
    from . import typed_constants as _constants

    axes, allowed = supplied_names(protocol, design)
    if not axes:
        return []
    plan_text = _constants.plan_text_of(protocol, design)
    found: list[str] = []
    for script, text in old_files.items():
        if script not in new_files:
            continue
        after = _setting_assigns(new_files[script])
        for (fn, name), (keys, default, line) in _setting_assigns(text).items():
            if set(keys) & allowed or not plan_defined(Read(script, line, keys, default, fallback=bool(default)), allowed, plan_text, (protocol, design)):
                continue
            new = after.get((fn, name))
            if new is not None and set(new[0]) & set(axes) and not (set(new[0]) - allowed):
                found.append(f"{script} line {line}: `{name}` was the plan's constant ({default}) and now reads the swept setting "
                             + " or ".join(f"`{k}`" for k in new[0]))
    return found


def rejects(old_files: dict[str, str], new_files: dict[str, str], protocol: dict[str, Any] | None,
            design: dict[str, Any] | None = None) -> str:
    """Why a repair of these files is not kept (:func:`substituted`), else ``""``."""
    got = substituted(old_files, new_files, protocol, design)
    return ("it replaced a constant the plan defines with a setting the study sweeps (" + "; ".join(got[:2]) + ")") if got else ""


def problems(files: dict[str, str], protocol: dict[str, Any] | None, design: dict[str, Any] | None = None) -> list[Read]:
    """The reads, in ``files`` (``{script name: text}``), of a setting the study does not have, and each number of runs per
    setting a script fixes that the protocol sets otherwise. Nothing about the first when the plan has no grid (there is
    nothing to compare with)."""
    out: list[Read] = []
    planned = _planned_runs(protocol)
    own = {str(r) for r in _search.part_runs(_search.study_grid(protocol))}  # a part's own count is the plan's too
    if planned is not None and any(re.search(r"^\s*def\s+run_trial\s*\(", text, re.MULTILINE) for text in files.values()):
        for script, text in files.items():
            out.extend(c for c in counts(text, script, planned) if c.default not in own)
    axes, allowed = supplied_names(protocol, design)
    if not axes:
        return out
    from . import typed_constants as _constants

    plan_text = _constants.plan_text_of(protocol, design)
    trees: dict[str, ast.Module] = {}
    for script, text in files.items():
        try:
            trees[script] = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
    # What FI follows from its own cell, the dict it hands the code (the trial contract's entry points and the record's
    # ``entry["cell"]``), through copies and the code's own calls: a read of such a dict is a read of a setting. No name
    # decides it: a dict called ``cell`` that FI never handed over is not judged.
    provenance = _provenance(trees)
    for script, tree in trees.items():
        for r, _nodes in _reads_of(tree, script, provenance):
            if set(r.keys) & allowed:
                continue
            if plan_defined(r, allowed, plan_text, (protocol, design)):
                continue  # the plan's own constant, with its fallback: not a setting the study lacks
            # A name with a fallback value that is like none of the study's is an optional setting the study never
            # sets, not a misspelt one: only a read that cannot be answered, or one that looks like a study setting
            # spelt another way, is a fault.
            if r.fallback and not any(_near(k, allowed) for k in r.keys):
                continue
            out.append(r)
    return out


def directive(found: list[Read], protocol: dict[str, Any] | None) -> str:
    """What to tell a repair: plain, naming each read, its line and the names the study really has. The instruction is the
    last thing in it (the repair path keeps the tail of a long message)."""
    axes, _allowed = supplied_names(protocol)
    lines = []
    for r in found[:8]:
        if r.planned is not None:
            lines.append(f"- {r.says(axes)}")
            continue
        hint = [h for h in _near(r.keys[0], axes)][:2]
        lines.append(f"- {r.says(axes)}" + (f" (did you mean {' or '.join(f'`{h}`' for h in hint)}?)" if hint else ""))
    tail = []
    if any(r.planned is None for r in found):
        tail.append(
            "A read of a setting that is not there silently gives its default, so every row would carry the same value "
            "and no error would show. Read each setting by the name the study gives it, with no fallback value. If the "
            "name is a fixed value the PLAN itself defines (a reference value, not a setting the study varies), it is not "
            "a setting: define it once under its own name in the code with the value the plan gives, and never replace it "
            "with a setting the study sweeps")
    if any(r.planned is not None for r in found):
        tail.append(
            "FI runs the trials the protocol states and hands the analysis every one of them; a number fixed in the code "
            "makes the analysis reject the record. Take the number of runs from the trials FI supplies (count them), "
            "not from a constant")
    return (
        "FI read the code before running it, and "
        + ("it fixes a number of runs that the protocol sets otherwise" if all(r.planned is not None for r in found)
           else "it reads a setting the study does not have" if all(r.planned is None for r in found)
           else "it does not match the study")
        + ":" + chr(10) + chr(10).join(lines)
        + chr(10) * 2 + ". ".join(tail) + ", and change nothing else."
    )


def plain_note(found: list[Read], protocol: dict[str, Any] | None) -> str:
    """One sentence for the stop and for run.log."""
    axes, _allowed = supplied_names(protocol)
    names = "; ".join(r.says(axes) for r in found[:3])
    if all(r.planned is not None for r in found):
        return f"the code fixes a number of runs that the protocol sets otherwise, so its analysis would not accept the trials ({names})"
    return f"the code reads a setting the study does not have, so a whole axis would not vary ({names})"


def record(found: list[Read], protocol: dict[str, Any] | None) -> dict[str, Any]:
    axes, _allowed = supplied_names(protocol)
    return {"settings_of_the_study": axes, "reads": [{"script": r.script, "line": r.line, "names": list(r.keys),
                                                      "default": r.default,
                                                      **({"protocol_runs": r.planned} if r.planned is not None else {})}
                                                     for r in found]}


def _fi_copies(code_dir: Path) -> set[str]:
    """The files at the top of ``code/`` that are FI's own, unchanged: their hash is the one FI recorded when it wrote them
    (core/code_project.py). They run the study and read FI's own trial record, whose keys are not settings of the study. A
    file of the same name that anyone changed, or that FI did not write, is the study's code and is checked like the rest."""
    from . import code_project as _project

    try:
        record = json.loads((code_dir.parent / _project.RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    out: set[str] = set()
    for name, sha in (record.items() if isinstance(record, dict) else []):
        path = code_dir / name
        if name.endswith(".py") and "/" not in name and path.is_file():
            try:
                text = path.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if sha in (_project._sha(text), _project._sha(text.replace("\r\n", "\n"))):
                out.add(name)
    return out


def code_files(code_dir: Path) -> dict[str, str]:
    """The scripts and package files of ``code/`` that run the study, not their tests, as ``{relative path: text}``."""
    out: dict[str, str] = {}
    code_dir = Path(code_dir)
    if not code_dir.is_dir():
        return out
    own = _fi_copies(code_dir)
    for path in sorted(code_dir.rglob("*.py")):
        rel = path.relative_to(code_dir)
        if rel.as_posix() in own:
            continue
        # code/skills/: FI's copy of the selected skills' files (Engine._skill_files_to_code), the skill's code.
        if "__pycache__" in rel.parts or "tests" in rel.parts or re.match(r"test_", path.name) or ".venv" in rel.parts \
                or rel.parts[0] == "skills":
            continue
        try:
            out[rel.as_posix()] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return out


def own_scope_nodes(fn: ast.AST) -> list[ast.AST]:
    """The nodes of a function that are its own: its statements, without the bodies of the functions, classes and lambdas
    defined inside it, except a nested function the function itself calls (by name) from its own scope."""
    nodes: list[ast.AST] = []
    nested: dict[str, ast.AST] = {}
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        nodes.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nested[node.name] = node
            continue
        if isinstance(node, (ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    used: set[str] = set()
    grew = True
    while grew:
        grew = False
        called = {n.func.id for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        for name, inner in nested.items():
            if name in called and name not in used:
                used.add(name)
                nodes.extend(ast.walk(inner))
                grew = True
    return nodes
