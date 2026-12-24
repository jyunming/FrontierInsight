"""A setting the code reads must be a setting the study has.

The simulation is called once per cell of the protocol's grid, and the analysis reads each cell back from FI's record
(``entry["cell"]``). A read of a name the grid does not have gives the default silently (``cell.get("x", 80.0)``), so one
misspelt name (the grid says ``rate``, the code reads ``rate_hz``) makes a whole axis collapse to one value with no
error anywhere. This reads the code with ``ast`` (it is never run) and finds every read of a setting by a name that is
not among the names the plan gives: the grid's axes, the settings the plan fixes, and the keys of the cases its
checks run at.

What is read is decided in two steps (:func:`problems`). The start is the name rule, as the check always read: a
parameter named ``cell`` / ``setting`` / ``settings``, the first parameter of ``run_cell`` / ``run_trial`` (the trial
contract's entry points, ``core/trial_runner.py``), those names in the module body, ``<expression>["cell"]`` /
``<expression>.get("cell")`` (how the analysis reads a cell out of FI's per-cell record), and names assigned from them.
FI then follows its own cell, the dict it hands the code, from the entry point and the record (:func:`_provenance`, over
all the files of one check), through names assigned from it or from a copy of it (``dict(cell)``, ``dict(cell, k=v)``,
``{**cell, "k": v}``) and calls of the code's own functions and classes (also ``functools.partial(f, cell)`` / an
executor's ``pool.submit(f, cell)``; a ``partial`` or ``submit`` of any other kind is a call like any other), and uses
that trace twice:

* It drops a read of the name rule only when the read is not reached by anywhere the cell may go (``Provenance.may``):
  a dict the code builds itself (its own constants, with a few values copied from the cell) handed to a parameter
  called ``settings`` is not FI's cell. Where the cell may go is followed generously (also ``a if c else b``, ``a or
  b``, a parameter's default; a call of something FI cannot name keeps the name rule for every function), and a name
  stops holding the cell only on proof: a comprehension's own variable over rows that are not FI's cells, a key a copy
  adds itself on a name bound exactly once and never emptied (:func:`_stable`), never a name bound twice
  (``settings = cell`` then ``settings = {..}`` keeps the name rule's read). One exception, kept on purpose: a dict FI
  cannot trace that IS called ``cell`` / ``setting`` / ``settings`` is still judged when the name read is spelt like a
  setting the study varies (``settings.get("rat", 1.0)`` beside ``rate``; not a plain ``settings["rat"]``, which stops the
  run when the name is not there), unless the module binds that name exactly once
  to a dict of its own and never fills it (:func:`_module_own`). Said plainly, what the drop rests on: that no path FI
  follows brings the cell to the dict; a path it does not follow (a function's return value, a list or an attribute
  the cell is stored in) is not seen, and a read through one is dropped like a read of the code's own dict.
* It adds a read the name rule misses where the cell surely goes (``Provenance.may`` false): a parameter the cell
  reaches holds it whatever it is called, a call reaching the function :class:`_Calls` resolves through names bound
  exactly once; a key a copy adds itself is not judged on that copy, a parameter every call hands such a copy, or a
  closure reading either (:func:`_own_keys`); a name the code gives a dict of its own for certain holds nothing from
  then on (:func:`_given_other`); a name bound again by a loop over rows that are not FI's cells holds those rows
  (:func:`_rebound`, :func:`_cells_of`). A function handed on as a value together with the cell in a way FI does not
  follow (``map(f, [cell])``, ``Thread(target=f, args=(cell,))``), or one a call may or may not reach, keeps the name
  rule (``Provenance.handed_on``).
* The repair guard (:func:`substituted`) is handed one file and keeps the name rule: a parameter named ``cell`` /
  ``setting`` / ``settings`` holds a setting.

A loop or comprehension variable called ``cell`` is not one of these when what it walks is a list the script builds itself from
its own summaries (``cells.append(result)``, :func:`_fresh_summaries`, a strict allow-list: a list filled only with new dict literals); a list FI supplies, a
parameter or anything it cannot see through is still read as settings.

What counts as a read: ``setting["k"]`` and ``setting.get("k"[, default])`` with a literal ``k``. Names written in a
chain of fallbacks (``cell.get("a", cell.get("b", 1.0))`` or ``cell.get("a") or cell.get("b")``) are one read that is
satisfied by any one of them, so a code that accepts several spellings is flagged only when none of them is a name
the study has. The fields of FI's per-cell record itself (``cell``, ``key``, ``metrics`` ...) are not settings. The check
is conservative: a read with a fallback value of a name that is like none of the study's settings is an optional setting
the study never sets, and is left alone; a computed key, ``in`` tests, ``**`` spreads and a function called by a string are not followed.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

    def says(self, supplied: list[str]) -> str:
        if self.planned is not None:
            return (f"{self.script} line {self.line}: fixes the number of runs per setting at {self.default} "
                    f"(`{self.keys[0]}`); the protocol runs {self.planned}")
        named = " or ".join(f"`{k}`" for k in self.keys)
        fallback = f" (and gives {self.default} when it is not there)" if self.default else ""
        have = ", ".join(f"`{n}`" for n in supplied[:8]) or "none"
        return f"{self.script} line {self.line}: reads the setting {named}{fallback}; the study's settings are {have}"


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


def _setting_like(node: ast.AST, names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names
    if _is_record_get(node):
        return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "copy":
            return _setting_like(node.func.value, names)
        if isinstance(node.func, ast.Name) and node.func.id == "dict" and len(node.args) == 1 and not node.keywords:
            return _setting_like(node.args[0], names)
    return False


def _read_of(node: ast.AST, names: set[str]) -> tuple[str, ast.AST | None] | None:
    """``(the key, the default expression)`` when ``node`` reads a setting by a literal key, else ``None``."""
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and _setting_like(node.value, names):
        key = _const_str(node.slice)
        return (key, None) if key is not None else None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _GET and node.args
            and _setting_like(node.func.value, names)):
        key = _const_str(node.args[0])
        if key is None:
            return None
        return key, node.args[1] if len(node.args) > 1 else None
    return None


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


def _grown(scope: ast.AST, names: set[str], copies: bool = True, may: bool = False) -> set[str]:
    """``names`` with every name ``scope`` assigns from a setting or a copy of one (``c = cell``, ``c = entry["cell"]``;
    with ``copies`` also ``c = dict(cell, k=v)``, ``c = {**cell, ..}``, and with ``may`` a value that may be the cell,
    :func:`_carries`) and every loop variable called ``cell`` over anything but the script's own summaries: the names that
    hold a setting in it. Without ``copies`` it is the name rule's growth, as it always was (``c = cell``, ``dict(cell)``,
    ``cell.copy()``, a record cell)."""
    names = set(names)
    nodes = sorted(_own_nodes(scope), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
    for node in nodes:
        if isinstance(node, ast.Assign) and (_carries(node.value, names, may) if copies else _setting_like(node.value, names)):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id in SETTING_NAMES:
            if not _fresh_summaries(node.iter, nodes):
                names.add(node.target.id)
    return names


def _given_other(scope: ast.AST, names: set[str]) -> dict[int, set[str]]:
    """For each node of ``scope``, the names holding a setting that the scope has given something else before it, for
    certain: a statement of the scope's own body (not inside an ``if``, a loop or a ``try``) that assigns the name a value
    made without the cell, one that names no setting and reads no record cell (``settings = cell`` then ``settings =
    {"rate": 1}``; not ``settings = normalise(settings)``). It counts from the statement after; a later statement that
    may give the name the cell again (assigns it anywhere) or fills it from the cell (``settings.update(cell)``,
    ``settings["rate"] = cell["rate"]``) ends it."""
    out: dict[int, set[str]] = {}
    gone: set[str] = set()

    def from_cell(nodes: list[ast.AST], name: str) -> bool:
        return any((isinstance(n, ast.Name) and n.id in names and n.id != name) or _is_record_get(n)
                   for x in nodes for n in ast.walk(x))

    def filled(stmt: ast.stmt) -> set[str]:
        """The names ``stmt`` fills with something made from the cell."""
        out_: set[str] = set()
        for n in ast.walk(stmt):
            if isinstance(n, (ast.Assign, ast.AugAssign)):
                for target in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    for sub in ast.walk(target):
                        if (isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name)
                                and from_cell([n.value], sub.value.id)):
                            out_.add(sub.value.id)
                if (isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)
                        and from_cell([n.value], n.target.id)):
                    out_.add(n.target.id)
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                  and from_cell([*n.args, *(k.value for k in n.keywords)], n.func.value.id)):
                out_.add(n.func.value.id)
        return out_

    for stmt in getattr(scope, "body", []) if not isinstance(scope, ast.Lambda) else []:
        if gone:
            for n in ast.walk(stmt):
                out[id(n)] = set(gone)
        stored = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        if (isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None
                and all(isinstance(x, ast.Name) for x in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]))):
            if any((isinstance(n, ast.Name) and n.id in names) or _is_record_get(n) for n in ast.walk(stmt.value)):
                gone -= stored
            else:
                gone |= stored & names
        else:
            gone -= stored
        gone -= filled(stmt)
    return out


def _given_settings(fn: ast.Lambda, outer: ast.AST, holders: set[str], parent: dict[int, ast.AST]) -> set[str]:
    """The parameters of the lambda ``fn`` (in ``outer``, whose names ``holders`` hold a setting) that are handed a
    setting: by a call of it with one (``(lambda c: ...)(cell)``, or ``f(cell)`` after ``f = lambda c: ...`` in
    ``outer``), or by a default (``lambda t, c=cell: ...``). A lambda's parameter is not a setting by its name: the
    ``cell`` of ``max(rows, key=lambda cell: cell["score"])`` is one of the rows."""
    positional = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
    given = {a.arg for a, d in zip(fn.args.args[::-1], fn.args.defaults[::-1]) if _setting_like(d, holders)}
    given |= {a.arg for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if d is not None and _setting_like(d, holders)}
    up = parent.get(id(fn))
    calls = [up] if isinstance(up, ast.Call) and up.func is fn else []
    if isinstance(up, ast.Assign) and up.value is fn and len(up.targets) == 1 and isinstance(up.targets[0], ast.Name):
        name = up.targets[0].id
        calls += [n for n in _own_nodes(outer) if isinstance(n, ast.Call) and _is_name(n.func, name)]
    for call in calls:
        given |= {p for p, arg in zip(positional, call.args) if _setting_like(arg, holders)}  # type: ignore[union-attr]
        given |= {k.arg for k in call.keywords if k.arg and _setting_like(k.value, holders)}  # type: ignore[union-attr]
    return given


@dataclass(frozen=True)
class Provenance:
    """Where FI's cell goes in the code of one check (:func:`_provenance`): the ``(script, line, column, parameter)`` of each
    function parameter some call hands the cell to, or a copy of it. A function is the one its call reaches
    (:class:`_Calls`), not every function of that name.

    ``handed_on``: the ``(script, line, column)`` of each function the code hands on as a value in a call that also hands
    on the cell (``map(f, [cell])``, ``Thread(target=f, args=(cell,))``), and of each function a call that hands on the
    cell may or may not reach (:meth:`_Calls.reached` not certain): which of its parameters gets the cell, or whether it
    is called at all, is not in the code FI reads, so its parameters named ``cell`` / ``setting`` / ``settings`` hold the
    cell (the name rule, kept for these functions only).

    ``by_name``: the parameters named ``cell`` / ``setting`` / ``settings`` and the module body hold a setting too, as
    under the name rule.

    ``may``: which question the trace answers. ``False`` (the reads FI adds to the name rule's): where the cell surely
    goes; a name the code gives a dict of its own for certain stops holding it (:func:`_given_other`), and so on.
    ``True`` (whether a read the name rule makes is FI's cell): wherever the cell may go; a name stops holding it only
    on proof (a name bound once, never filled: :func:`_stable`; a comprehension's own variable), and a call that may
    reach a function FI cannot name keeps the name rule for every function (:meth:`_Calls.unbounded`)."""

    holders: frozenset[tuple[str, int, int, str]] = frozenset()
    handed_on: frozenset[tuple[str, int, int]] = frozenset()
    by_name: bool = False
    #: ``(script, line, column, parameter, name)``: a parameter handed a copy of the cell that the code gives ``name``
    #: itself, by every call that hands it the cell (``helper(dict(cell, extra=1))``, :func:`_own_keys`).
    given: frozenset[tuple[str, int, int, str, str]] = frozenset()
    may: bool = False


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

    A call is resolved for certain only through names bound exactly once (:meth:`reached`, :func:`_bindings`): a bare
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

    A call that is not resolved may reach any function whose name the call, an import of it or any binding of it gives
    (:meth:`_called_names`), or none of the code's: it is not certain (the second value of :meth:`reached`), and FI keeps
    the name rule for those functions (:func:`_provenance`), as it judged them before the cell was followed. A call of
    something FI cannot name at all (:meth:`unbounded`) that hands on the cell keeps the name rule for every function."""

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
        self._bound: dict[int, dict[str, list[ast.AST]]] = {}
        self._value_of: dict[int, ast.AST] | None = None
        self._attrs: dict[str, list[ast.AST]] | None = None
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

    def _narrowed(self, script: str, func: ast.AST) -> set[str] | None:
        """The scripts the function a call names is defined in, when the code says; ``None``: any script."""
        if isinstance(func, ast.Name):
            if func.id in self.top.get(script, set()):
                return {script}
            module, name = self.imports.get(script, {}).get(func.id, ("", None))
            return self._scripts(module) if name is not None else None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            module, name = self.imports.get(script, {}).get(func.value.id, ("", None))
            if name is None:
                return self._scripts(module) or None
            return self._scripts(f"{module}.{name}" if module else name) or None
        return None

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
        """Whether ``scope`` binds ``name`` exactly once, in any way (:func:`_bindings`)."""
        return len(self.bindings(scope, name)) == 1

    def bindings(self, scope: ast.AST, name: str) -> list[ast.AST]:
        """:func:`_bindings`, kept for the life of this object."""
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
                scope: ast.AST | None = None) -> tuple[list[tuple[str, ast.AST, bool]], bool]:
        """``(script, function, is a constructor's __init__)`` for each function of the code a call of ``func`` in ``scope``
        reaches, and whether that is certain. Not certain: every function of that name in the code (narrowed to the
        script the call names when it says one), any of which may or may not be the one called."""
        resolved = self._resolve(func, scope) if scope is not None else None
        if resolved is not None:
            return resolved
        name = _callee(func)
        if not name:
            return [], True
        names = self._called_names(script, func, scope)
        found = [(s, fn, False) for n in names for s, fn in self.defs.get(n, [])
                 if not isinstance(func, ast.Name) or id(fn) not in self.methods]
        found += [(s, m, True) for n in names for s, c in self.classes.get(n, []) for m in c.body
                  if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == "__init__"]
        if len(names) == 1:  # only the name the call says: narrowed to the script it names, when it says one
            where = self._narrowed(script, func)
            found = [f for f in found if where is None or f[0] in where] or found
        return found, False

    def _bound_values(self, name: str, scope: ast.AST | None) -> list[ast.AST] | None:
        """The bindings of ``name`` in the nearest scope around ``scope`` that binds it (``[]``: none does, a built-in or
        a name of the module that is read in it); ``None`` when that is not known."""
        s = scope
        while s is not None:
            if not isinstance(s, ast.ClassDef):
                got = self.bindings(s, name)
                if got:
                    return got
            s = self.owner.get(id(s))
        return []

    def _called_names(self, script: str, func: ast.AST, scope: ast.AST | None) -> set[str]:
        """The names of the code's functions and classes a call of ``func`` that is not resolved for certain may reach:
        the name the call says, the name an import of it gives (``from m import f as g``: ``f``), and the names of what
        any binding of it is assigned (``f = a`` and ``f = b``: ``a`` and ``b``), a few steps on; for a method, also the
        names of what any ``obj.<name> = f`` or class-body ``<name> = f`` assigns."""
        name = _callee(func) or ""
        names, todo = {name}, [(func, scope, 0)]
        while todo:
            expr, at, depth = todo.pop()
            if depth > 3:
                continue
            if isinstance(expr, ast.Name):
                for b in (self._bound_values(expr.id, at) or []) if at is not None else []:
                    if isinstance(b, (ast.Import, ast.ImportFrom)):
                        names |= {a.name.split(".")[-1] for a in b.names if (a.asname or a.name) == expr.id}
                    elif isinstance(b, ast.Name):
                        up = self._assigned_value(b)
                        if isinstance(up, (ast.Name, ast.Attribute)) and _callee(up):
                            names.add(_callee(up) or "")
                            todo.append((up, at, depth + 1))
                imported = self.imports.get(script, {}).get(expr.id, ("", None))[1]
                if imported and expr.id not in self.top.get(script, set()):
                    names.add(imported)
            elif isinstance(expr, ast.Attribute):
                for value in self._attr_values(expr.attr):
                    if isinstance(value, (ast.Name, ast.Attribute)) and _callee(value):
                        names.add(_callee(value) or "")
        names.discard("")
        return names

    def _assigned_value(self, target: ast.Name) -> ast.AST | None:
        """The value a plain assignment gives the name ``target`` (``None``: it is bound some other way)."""
        if self._value_of is None:
            self._value_of = {}
            for tree in self.trees.values():
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                        for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                            if isinstance(t, ast.Name):
                                self._value_of[id(t)] = node.value
        return self._value_of.get(id(target))

    def _attr_values(self, attr: str) -> list[ast.AST]:
        """What the code assigns to an attribute or a class-body name ``attr`` anywhere (``obj.run = f``, ``run = f``)."""
        if self._attrs is None:
            self._attrs = {}
            for tree in self.trees.values():
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                        for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                            if isinstance(t, ast.Attribute):
                                self._attrs.setdefault(t.attr, []).append(node.value)
                    elif isinstance(node, ast.ClassDef):
                        for st in node.body:
                            if isinstance(st, ast.Assign):
                                for t in st.targets:
                                    if isinstance(t, ast.Name):
                                        self._attrs.setdefault(t.id, []).append(st.value)
        return self._attrs.get(attr, [])

    def unbounded(self, func: ast.AST, scope: ast.AST | None) -> bool:
        """Whether a call of ``func`` may reach a function of the code that FI cannot name: the called thing is not a name
        or an attribute (``table[k](..)``, ``make()(..)``, ``getattr(m, s)(..)``), or a name bound in some way other than a
        ``def``, a ``class``, an import or an assignment of another name (a parameter, a loop variable, the result of a
        call: ``fn(cell)`` after ``fn = make()``). A method call ``obj.run(..)`` is bounded by its name."""
        if isinstance(func, ast.Attribute):
            return False
        if isinstance(func, ast.Lambda):
            return False
        if not isinstance(func, ast.Name):
            return True
        seen: set[int] = set()
        todo: list[tuple[ast.Name, ast.AST | None]] = [(func, scope)]
        while todo:
            expr, at = todo.pop()
            for b in self._bound_values(expr.id, at) or []:
                if id(b) in seen:
                    continue
                seen.add(id(b))
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                    continue
                if isinstance(b, ast.Name):
                    value = self._assigned_value(b)
                    if isinstance(value, ast.Name):
                        todo.append((value, at))
                        continue
                    if isinstance(value, (ast.Attribute, ast.Lambda)):
                        continue
                return True
        return False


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


def _carries(arg: ast.AST, held: set[str], may: bool = False) -> bool:
    """Whether a call argument hands on FI's cell or a copy of it, also with settings added (``dict(cell, k=v)``,
    ``{**cell, "k": v}``). With ``may``, also a value that is the cell on some path: either side of ``a if c else b``, any
    operand of ``a or b`` / ``a and b``, the value of ``(x := cell)``."""
    if _setting_like(arg, held):
        return True
    if may:
        if isinstance(arg, ast.IfExp):
            return _carries(arg.body, held, may) or _carries(arg.orelse, held, may)
        if isinstance(arg, ast.BoolOp):
            return any(_carries(v, held, may) for v in arg.values)
        if isinstance(arg, ast.NamedExpr):
            return _carries(arg.value, held, may)
    if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "dict" and len(arg.args) == 1
            and _setting_like(arg.args[0], held)):
        return True
    return isinstance(arg, ast.Dict) and any(k is None and _setting_like(v, held) for k, v in zip(arg.keys, arg.values))


def _parts(call: ast.Call) -> list[ast.AST]:
    """What a call hands on: its arguments and keyword values, and the items of a list, tuple, set or dict written out
    among them (``map(f, [cell])``, ``Thread(target=f, args=(cell,))``), at any depth."""
    out: list[ast.AST] = []
    stack = [*call.args, *(k.value for k in call.keywords)]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Starred):
            stack.append(node.value)
            continue
        out.append(node)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            stack.extend(node.elts)
        elif isinstance(node, ast.Dict):
            stack.extend(v for v in node.values if v is not None)
    return out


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


def _provenance(trees: dict[str, ast.Module], may: bool = False) -> Provenance:
    """Which function parameters FI's cell reaches in the code (``{script: parsed tree}``), whatever they are called.

    FI hands the code its cell in two ways only: as the first parameter of the trial contract's entry points (``ENTRIES``)
    and in its per-cell record (``entry["cell"]``). The cell is followed from there through assignments, copies (``dict(c)``,
    ``c.copy()``, ``dict(c, k=v)``, ``{**c, ..}``) and calls across the files, to a fixed point. A call reaches the function
    :class:`_Calls` resolves it to, with its positional and keyword arguments: ``f(..)``, ``mod.f(..)``, ``obj.f(..)`` (less
    the receiver, :meth:`_Calls.receiver`), a class ``Cls(..)`` as its ``__init__`` (less the receiver), and
    ``functools.partial(f, ..)`` / an executor's ``pool.submit(f, ..)`` (:meth:`_Calls.hands_on`) as ``f(..)``;
    ``f(*(cell,))`` as ``f(cell)``. A function a call may or may not reach (the call is not resolved for certain), and one
    handed on as a value with the cell in any other way (``map(f, [cell])``, ``pool.map(f, cells)``, a thread's
    ``target``), keeps the name rule (``Provenance.handed_on``). A function called by a string is not followed.

    ``may`` (see :class:`Provenance`): the cell is followed wherever it may go: also through ``a if c else b`` / ``a or
    b`` and a parameter's default, a name stops holding it only on proof, and when a call that hands on the cell may
    reach a function FI cannot name (:meth:`_Calls.unbounded`), every function keeps the name rule. A key a copy adds is
    the code's own on a parameter only when every call that hands that parameter the cell adds it."""
    calls = _Calls(trees)
    holders: set[tuple[str, int, int, str]] = set()
    handed_on: set[tuple[str, int, int]] = set()
    given: frozenset[tuple[str, int, int, str, str]] = frozenset()
    every = {_where(s, fn) for defs in calls.defs.values() for s, fn in defs}
    escaped = False
    for _round in range(64):
        before = len(holders), len(handed_on), given
        so_far = Provenance(frozenset(holders), frozenset(handed_on), given=given, may=may)
        offered: dict[tuple[str, int, int, str], list[set[str]]] = {}  # per parameter: the keys each call's copy adds
        for script, tree in trees.items():
            own_by = _seen_own_keys(tree, script, Provenance(given=given, may=may))
            for scope, names in _scopes(tree, so_far, script):
                grown = _grown(scope, names, may=may)
                nodes = _own_nodes(scope)
                other = {} if may else _given_other(scope, grown)
                own = own_by.get(id(scope), {})

                def adds(arg: ast.AST) -> set[str]:
                    return _copy_adds(arg) | (own.get(arg.id, set()) if isinstance(arg, ast.Name) else set())

                def alias(func: ast.AST) -> ast.AST:
                    """``f`` of ``f = helper`` (the scope binds ``f`` exactly once, by that assignment): ``helper``."""
                    if isinstance(func, ast.Name) and func.id not in calls.top.get(script, set()):
                        got = _assignments_of(func.id, nodes)
                        if (got and len(got) == 1 and isinstance(got[0], (ast.Name, ast.Attribute))
                                and len(calls.bindings(scope, func.id)) == 1):
                            return got[0]
                    return func

                if may:  # a parameter whose default is the cell (``def helper(opts=cell)``)
                    for fn in nodes:
                        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            pairs = [*zip(fn.args.args[::-1], fn.args.defaults[::-1]),
                                     *((a, d) for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if d is not None)]
                            holders.update((*_where(script, fn), a.arg) for a, d in pairs if _carries(d, grown, may))
                for call in nodes:
                    if not isinstance(call, ast.Call):
                        continue
                    held = grown - other.get(id(call), set())
                    if calls.hands_on(call.func, scope) and call.args and _callee(call.args[0]):
                        call = ast.Call(func=call.args[0], args=list(call.args[1:]), keywords=list(call.keywords))
                    call = ast.Call(func=alias(call.func), args=call.args, keywords=call.keywords)
                    parts = _parts(call)
                    if may and not escaped and calls.unbounded(call.func, scope) and any(_carries(p, held, may) for p in parts):
                        escaped = True  # it may reach any function of the code: the name rule for all of them
                    found, certain = calls.reached(script, call.func, scope)
                    for where, fn, ctor in found:
                        params = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]  # type: ignore[attr-defined]
                        if calls.receiver(call.func, fn, ctor, scope):
                            params = params[1:]
                        handed = [(p, arg) for p, arg in zip(params, _positional(call)) if arg is not None]
                        handed += [(k.arg, k.value) for k in call.keywords if k.arg]
                        for p, arg in handed:
                            if not _carries(arg, held, may):
                                continue
                            if certain:
                                holders.add((*_where(where, fn), p))
                                offered.setdefault((*_where(where, fn), p), []).append(adds(arg))
                            else:  # it may not be the function called: the name rule only, as before the cell was followed
                                handed_on.add(_where(where, fn))
                    if any(_carries(p, held, may) or _cells_of(p, held, nodes) for p in parts):
                        for ref in parts:
                            if isinstance(ref, (ast.Name, ast.Attribute)) and not _carries(ref, held, may):
                                handed_on.update(_where(where, fn) for where, fn, _ctor in calls.reached(script, alias(ref), scope)[0])
        given = frozenset((*k, key) for k, sets in offered.items() for key in set.intersection(*sets))
        if escaped:
            handed_on |= every
        if (len(holders), len(handed_on), given) == before:
            return Provenance(frozenset(holders), frozenset(handed_on), given=given, may=may)
    # not settled: no key counts as the code's own on a parameter
    return Provenance(frozenset(holders), frozenset(handed_on), may=may)


def _copy_adds(value: ast.AST) -> set[str]:
    """The names a copy of a dict is given where it is made (``dict(d, k=v)``, ``{**d, "k": v}``): ``{"k"}``."""
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "dict" and len(value.args) == 1:
        return {k.arg for k in value.keywords if k.arg}
    if isinstance(value, ast.Dict) and any(k is None for k in value.keys):
        return {s for k in value.keys if (s := _const_str(k)) is not None}
    return set()


def _own_keys(scope: ast.AST, script: str, provenance: Provenance | None,
              module: ast.Module | None = None) -> dict[str, set[str]]:
    """``{name: the names the code gives it itself}`` in ``scope``: a name assigned a copy that adds them (``clone =
    dict(cell, extra=1)``), and a parameter some call hands such a copy (``Provenance.given``). A read of one of them on
    that name is answered by the code, not a setting the study lacks; on any other name (the cell itself) it is judged.
    With ``provenance.may``, only a name :func:`_stable` in ``scope`` keeps its keys: one bound again (``clone = cell``,
    then ``clone = dict(cell, k=1)``) or whose keys may be taken away (``del clone["k"]``) has none of its own."""
    out: dict[str, set[str]] = {}
    if provenance is not None and isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        here = _where(script, scope)
        for s, line, col, param, key in provenance.given:
            if (s, line, col) == here:
                out.setdefault(param, set()).add(key)
    for n in _own_nodes(scope):
        if isinstance(n, ast.Assign) and (keys := _copy_adds(n.value)):
            for target in n.targets:
                if isinstance(target, ast.Name):
                    out.setdefault(target.id, set()).update(keys)
    if provenance is not None and provenance.may:  # only on proof: the name bound once, its keys never taken away
        out = {name: keys for name, keys in out.items() if _stable(scope, name, set(), module)}
    return out


def _seen_own_keys(tree: ast.Module, script: str, provenance: Provenance | None) -> dict[int, dict[str, set[str]]]:
    """:func:`_own_keys` of each scope of ``tree`` (by ``id``), with those of the functions around it for the names it does
    not bind itself: a closure or a lambda reads the copy of the function it is in (``clone = dict(cell, extra=1)``, then
    ``def helper(): return clone["extra"]``). Scopes are seen as :func:`_scopes` sees them: a function at the top of the
    module does not see the module's names, a lambda there does."""
    parent: dict[int, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[id(child)] = node
    out = {id(tree): _own_keys(tree, script, provenance, tree)}
    for node in ast.walk(tree):  # breadth first: an enclosing function before the ones inside it
        if not isinstance(node, _FUNCTIONS):
            continue
        own = _own_keys(node, script, provenance, tree)
        up = parent.get(id(node))
        while up is not None and not isinstance(up, _FUNCTIONS):
            up = parent.get(id(up))
        if up is None and isinstance(node, ast.Lambda):
            up = tree
        if up is not None:
            mine = _locals(node)
            for name, keys in out.get(id(up), {}).items():
                if name not in mine:
                    own.setdefault(name, set()).update(keys)
        out[id(node)] = own
    return out


def _cells_of(iterable: ast.AST, names: set[str], nodes: list[ast.AST] | None = None) -> bool:
    """Whether a loop walks FI's cells: a setting itself, a list, tuple or set written out with the cell or a copy of it
    in it (``(cell,)``, ``[dict(cell)]``, ``[*cells]``), a comprehension whose element is FI's record cell or the
    comprehension's own variable over FI's cells (``[r["cell"] for r in rows]``, ``(dict(c) for c in cells)``), or a name
    the scope assigns such a comprehension to (``cells = [r["cell"] for r in rows]``); also any of these sorted, listed,
    reversed or sliced (``sorted(cells)``, ``cells[1:]``). An outer name that merely shares the element's name does not
    count."""
    while True:  # ``sorted(x, key=..)``, ``list(x)``, ``x[1:]`` walk the same items
        if (isinstance(iterable, ast.Call) and len(iterable.args) == 1 and isinstance(iterable.func, ast.Name)
                and iterable.func.id in ("sorted", "list", "tuple", "reversed", "set")):
            iterable = iterable.args[0]
        elif isinstance(iterable, ast.Subscript) and isinstance(iterable.slice, ast.Slice):
            iterable = iterable.value
        else:
            break
    if _setting_like(iterable, names):
        return True
    if isinstance(iterable, (ast.List, ast.Tuple, ast.Set)):
        return any(_cells_of(e.value, names, nodes) if isinstance(e, ast.Starred) else _carries(e, names)
                   for e in iterable.elts)
    if isinstance(iterable, ast.Name) and nodes:
        return any(isinstance(n, ast.Assign) and any(_is_name(x, iterable.id) for x in n.targets)
                   and _cells_of(n.value, names) for n in nodes)
    return isinstance(iterable, (ast.ListComp, ast.GeneratorExp, ast.SetComp)) and _setting_like(iterable.elt, {
        g.target.id for g in iterable.generators if isinstance(g.target, ast.Name) and _setting_like(g.iter, names)})


def _rebound(node: ast.AST, names: set[str], nodes: list[ast.AST], loops: bool = True) -> set[str]:
    """The names holding a setting that the loop or comprehension ``node`` binds again over something that is not FI's
    cells (``c = entry["cell"]``, then ``[c["score"] for c in rows]``): inside it they hold that thing, not a setting.
    A name called ``cell`` / ``setting`` / ``settings`` is left to the summaries rule (:func:`_fresh_summaries`). Without
    ``loops``, only a comprehension's own variable (a name of its own scope, bound once there), not a ``for`` statement's
    target, which binds the function's name a second time."""
    if isinstance(node, ast.For) and loops:
        target = node.target
        return ({target.id} if isinstance(target, ast.Name) and target.id not in SETTING_NAMES and target.id in names
                and not _cells_of(node.iter, names, nodes) else set())
    if isinstance(node, _COMPREHENSIONS):
        return {g.target.id for g in node.generators if isinstance(g.target, ast.Name) and g.target.id not in SETTING_NAMES
                and g.target.id in names and not _cells_of(g.iter, names, nodes)}
    return set()


def _scopes(tree: ast.Module, provenance: Provenance | None = None, script: str = "") -> list[tuple[ast.AST, set[str]]]:
    """Each function and lambda with the names in it that hold a setting, and the module body with its own.

    With no ``provenance`` (the name rule), a parameter named ``cell`` / ``setting`` / ``settings`` holds a setting, and so do
    those names in the module body. With one, a function's holders are the parameters FI's cell is traced to, whatever
    their names, and the module body holds the cell only through FI's record (``x["cell"]``, a loop over it); with
    ``provenance.by_name`` the name rule's holders are added to those. The first parameter of an entry point holds the
    cell either way.

    A function or lambda defined inside another function sees the names of the enclosing one that it does not bind
    itself, so a setting read in a closure or a callback (``lambda: cell["sigma"]``, ``solve_ivp(lambda t, y:
    -cell["k"] * y, ...)``, ``def model(x): return x * c["a"]``) is a read of the function it is in; so is one in a
    lambda of the module body. A function defined at the top of the module does not see the module's names (as
    before). A lambda's own parameter holds a setting only when the lambda is handed one (:func:`_given_settings`). With
    a provenance, a name an enclosing loop or comprehension binds again over something that is not FI's cells
    (:func:`_rebound`) is not seen inside it (``sorted(c["a"], key=lambda k: c["a"][k]) for c in rows``)."""
    parent: dict[int, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[id(child)] = node

    def enclosing(node: ast.AST) -> ast.AST | None:
        up = parent.get(id(node))
        while up is not None and not isinstance(up, _FUNCTIONS):
            up = parent.get(id(up))
        if up is None and isinstance(node, ast.Lambda):
            return tree
        return up

    def rebound_around(node: ast.AST, outer: ast.AST) -> set[str]:
        """The names the loops and comprehensions of ``outer`` around ``node`` bind again over other rows."""
        names = held.get(id(outer), set())
        nodes = sorted(_own_nodes(outer), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
        gone: set[str] = set()
        child, up = node, parent.get(id(node))
        while up is not None and up is not outer:
            if not (isinstance(up, ast.For) and child in (up.iter, up.target)):
                gone |= _rebound(up, names, nodes, loops=not may)
            child, up = up, parent.get(id(up))
        return gone

    by_name = provenance is None or provenance.by_name
    may = provenance is not None and provenance.may
    copies = provenance is not None  # without a provenance: the name rule's growth, exactly as it was
    top = set(SETTING_NAMES) if by_name else set()
    held: dict[int, set[str]] = {id(tree): _grown(tree, top, copies, may)}
    out: list[tuple[ast.AST, set[str]]] = []
    for node in ast.walk(tree):  # breadth first: an enclosing function before the ones inside it
        if not isinstance(node, _FUNCTIONS):
            continue
        args = _params(node)
        outer = enclosing(node)
        if isinstance(node, ast.Lambda):
            names = _given_settings(node, outer, held.get(id(outer), set()), parent) if outer is not None else set()
        else:
            names = {a for a in args if a in SETTING_NAMES} if by_name else set()
            if provenance is not None:
                names |= {a for a in args if (*_where(script, node), a) in provenance.holders}
                if _where(script, node) in provenance.handed_on:  # handed on with the cell in a way FI cannot follow
                    names |= {a for a in args if a in SETTING_NAMES}
            if node.name in ENTRIES and args:
                names.add(args[0])
        if outer is not None:
            mine = _locals(node)
            gone = rebound_around(node, outer) if provenance is not None else set()
            names |= {n for n in held.get(id(outer), set()) if n not in mine and n not in gone}
        held[id(node)] = _grown(node, names, copies, may)
        out.append((node, names))
    out.append((tree, set(top)))
    return out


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
_LOOKS = frozenset({"values", "keys", "items", "get", "copy"})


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


def _bindings(scope: ast.AST, name: str) -> list[ast.AST]:
    """Every place that binds ``name`` in ``scope``, as Python scopes names: a parameter, an assignment (plain, augmented,
    annotated with a value, a tuple target, ``:=``), a ``del``, a ``for`` / ``with`` / ``except`` / ``match`` target, an
    import, a ``def`` or ``class`` of that name, and a store in a nested function that writes the name back (``nonlocal``
    in a function, ``global`` in a module). A comprehension's own variable is not the scope's. A name bound once has one."""
    return _binding_index(scope).get(name, [])


def _binding_index(scope: ast.AST) -> dict[str, list[ast.AST]]:
    """:func:`_bindings` of every name of ``scope`` at once."""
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


#: Methods that read a dict and never add a key to it or take one away.
_READS_ONLY = frozenset({"get", "keys", "values", "items", "copy", "__contains__", "__getitem__"})


def _stable(scope: ast.AST, name: str, held: set[str], module: ast.Module | None = None) -> bool:
    """Whether ``name``, bound in ``scope``, is bound exactly once (:func:`_bindings`) and never filled, emptied or handed
    on to be changed, wherever it is seen (``scope`` and the functions inside it that do not bind the name themselves).
    Every use must be one of: a read ``name[k]`` / ``k in name`` / ``name.get(k)`` (also ``.keys()``, ``.items()``,
    ``.values()``, ``.copy()``), a loop over it, ``name[k] = v`` and ``name.setdefault(k, v)`` with a literal ``k`` and a
    ``v`` that names nothing in ``held`` and reads no record cell, and a positional argument of a call that does not change
    it (:func:`_unchanging`: ``len``, ``print``, ``str``, ``repr``, ``isinstance``, ``sorted``, the copies ``list`` /
    ``dict`` / ``tuple``, ``json.dumps``). Anything else (``.update``, ``|=``, ``del``, ``.pop``, ``x = name``, a
    container holding it, a computed key, any other call it is handed to: ``load(name)`` may fill it) is not proof.
    ``module``: the module ``scope`` is in, where a name like ``len`` may be bound again (``scope`` itself when omitted)."""
    if len(_bindings(scope, name)) != 1:
        return False
    tree = module if module is not None else scope
    parent: dict[int, ast.AST] = {}
    for node in ast.walk(scope):
        for child in ast.iter_child_nodes(node):
            parent[id(child)] = node

    def cell_in(nodes: list[ast.AST]) -> bool:
        return any((isinstance(n, ast.Name) and n.id in held) or _is_record_get(n) for x in nodes for n in ast.walk(x))

    def seen(node: ast.AST) -> bool:  # the use is of the name bound in ``scope``, not one a nested function binds itself
        up = parent.get(id(node))
        while up is not None and up is not scope:
            if isinstance(up, _FUNCTIONS) and name in _locals(up):
                return False
            if isinstance(up, _COMPREHENSIONS) and any(
                    any(isinstance(t, ast.Name) and t.id == name for t in ast.walk(g.target)) for g in up.generators):
                return False
            up = parent.get(id(up))
        return True

    for node in ast.walk(scope):
        if not (isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)) or not seen(node):
            continue
        up = parent.get(id(node))
        if isinstance(up, ast.Subscript) and up.value is node:
            if isinstance(up.ctx, ast.Load):
                continue
            target_of = parent.get(id(up))
            if (isinstance(up.ctx, ast.Store) and _const_str(up.slice) is not None and isinstance(target_of, ast.Assign)
                    and not cell_in([target_of.value])):
                continue
            return False
        if isinstance(up, ast.Attribute) and up.value is node:
            call = parent.get(id(up))
            if not (isinstance(call, ast.Call) and call.func is up):
                return False
            if up.attr in _READS_ONLY:
                continue
            if up.attr == "setdefault" and call.args and _const_str(call.args[0]) is not None and not cell_in(call.args[1:]):
                continue
            return False
        if isinstance(up, ast.Compare) and node in up.comparators and all(isinstance(o, (ast.In, ast.NotIn)) for o in up.ops):
            continue
        if isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)) and up.iter is node:
            continue
        if isinstance(up, ast.Call) and node in up.args and _unchanging(up.func, tree):
            continue
        return False
    return True


#: Built-in calls that never change a dict handed to them (``list`` / ``dict`` / ``tuple`` make a new object).
_UNCHANGING = frozenset({"len", "print", "str", "repr", "isinstance", "sorted", "list", "dict", "tuple"})


def _unchanging(func: ast.AST, tree: ast.AST) -> bool:
    """Whether a call of ``func`` is one of :data:`_UNCHANGING` (a name nothing in ``tree`` binds, so Python's own) or
    ``json.dumps`` (``json`` bound in ``tree`` only by ``import json``): calls that read a dict handed to them and never
    add a key to it or take one away."""
    if isinstance(func, ast.Name):
        return func.id in _UNCHANGING and not _bound_anywhere(tree, func.id)
    if not (isinstance(func, ast.Attribute) and func.attr == "dumps" and isinstance(func.value, ast.Name)
            and func.value.id == "json"):
        return False
    found = _bound_anywhere(tree, "json")
    return bool(found) and all(isinstance(b, ast.Import) and any(a.name == "json" and a.asname in (None, "json")
                                                                 for a in b.names) for b in found)


def _bound_anywhere(tree: ast.AST, name: str) -> list[ast.AST]:
    """Every node of ``tree``, in any of its scopes, that binds ``name`` (:func:`_bindings` over every scope)."""
    found = list(_bindings(tree, name))
    for node in ast.walk(tree):
        if node is not tree and isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            found += _bindings(node, name)
    return found


def _fresh_dict(value: ast.AST, nodes: list[ast.AST]) -> bool:
    """Whether ``value`` is positively a new summary dict: a dict literal with no ``**`` entry, or a name assigned exactly once
    in this scope from one and never changed with ``.update`` / ``|=``."""
    if isinstance(value, ast.Dict):
        return all(k is not None for k in value.keys)
    if not isinstance(value, ast.Name):
        return False
    got = _assignments_of(value.id, nodes)
    if got is None or len(got) != 1 or not (isinstance(got[0], ast.Dict) and all(k is not None for k in got[0].keys)):
        return False
    name = value.id
    for n in nodes:
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Attribute) and _is_name(n.func.value, name) and n.func.attr not in _LOOKS:
                return False
            handed = [*n.args, *(k.value for k in n.keywords)]
            appended = isinstance(n.func, ast.Attribute) and n.func.attr == "append"
            if any(isinstance(a, ast.Starred) and _is_name(a.value, name) for a in n.args):
                return False
            if not appended and any(_is_name(a, name) for a in handed):
                return False  # handed to a call that may change it
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]
            if any(isinstance(sub, ast.Subscript) and _is_name(sub.value, name) for t in targets for sub in ast.walk(t)):
                return False  # ``name[k] = v``, ``name[k] += v``, ``del name[k]``: its contents change
    return True


def _fresh_summaries(iterable: ast.AST, nodes: list[ast.AST], depth: int = 0) -> bool:
    """Whether ``iterable`` is a local list of the script's own summaries, which a loop variable called ``cell`` then walks
    without holding a setting. A strict allow-list: it must be positively known, and anything else is read as settings.
    Recognised: a name assigned once as an empty ``[]`` / ``{}`` and filled only by ``.append(x)`` / ``name[k] = x`` with at
    least one fill, every ``x`` a fresh summary dict (:func:`_fresh_dict`); or a name assigned once from a list comprehension
    that keeps (does not change) the items of such a list (``[c for c in cells if ...]``). A parameter, FI's record, a call, a
    subscript, an ``extend``, a ``dict(...)`` or a value of unknown origin among the fills is not recognised."""
    while True:  # ``sorted(x)``, ``list(x)``, ``x.values()`` walk the same items
        if (isinstance(iterable, ast.Call) and len(iterable.args) == 1 and not iterable.keywords
                and isinstance(iterable.func, ast.Name) and iterable.func.id in ("sorted", "list", "tuple", "reversed")):
            iterable = iterable.args[0]
        elif (isinstance(iterable, ast.Call) and not iterable.args and not iterable.keywords
              and isinstance(iterable.func, ast.Attribute) and iterable.func.attr == "values"):
            iterable = iterable.func.value
        else:
            break
    if not isinstance(iterable, ast.Name) or depth > 4:
        return False
    name = iterable.id
    assigned = _assignments_of(name, nodes)
    if assigned is None or len(assigned) != 1:
        return False
    fills: list[ast.AST] = []
    for node in nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and _is_name(node.func.value, name):
            if node.func.attr in _LOOKS:
                continue
            if node.func.attr != "append" or len(node.args) != 1 or node.keywords:
                return False
            fills.append(node.args[0])
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Subscript) and _is_name(t.value, name) for t in node.targets):
            fills.append(node.value)
        elif isinstance(node, (ast.AugAssign, ast.Delete)) and any(
                isinstance(n, ast.Name) and n.id == name for n in ast.walk(node)):
            return False
    value = assigned[0]
    if isinstance(value, ast.ListComp):
        if fills or len(value.generators) != 1:
            return False
        g = value.generators[0]
        return (isinstance(g.target, ast.Name) and _is_name(value.elt, g.target.id)
                and _fresh_summaries(g.iter, nodes, depth + 1))
    empty = (isinstance(value, ast.List) and not value.elts) or (isinstance(value, ast.Dict) and not value.keys)
    return empty and bool(fills) and all(_fresh_dict(f, nodes) for f in fills)


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def reads(source: str, script: str, provenance: Provenance | None = None) -> list[Read]:
    """Every read of a setting by a literal name in ``source`` (see the module docstring). ``provenance``: where FI's cell
    goes in the code this script is part of (:func:`_provenance`); ``None`` reads by the name rule. Never raises: a script
    that does not parse has none to report (it fails on its own)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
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


def _reads_of(tree: ast.Module, script: str, provenance: Provenance | None) -> list[tuple[Read, frozenset[int]]]:
    """:func:`reads` of a parsed script, each read with the ids of the nodes it is made of. With no provenance it is the
    name rule exactly as it always read (no copy, no key a copy adds, no name given something else, no loop binding a
    name again): the reads :func:`problems` starts from."""
    found: dict[int, tuple[ast.AST, str, ast.AST | None]] = {}
    tested, caught = _guards(tree)
    may = provenance is not None and provenance.may
    own_by = _seen_own_keys(tree, script, provenance) if provenance is not None else {}
    for scope, names in _scopes(tree, provenance, script):
        names = set(names)
        nodes = sorted(_own_nodes(scope), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
        # A name assigned from a setting holds one too (``c = entry["cell"]``), in the order the code assigns them. A loop
        # or comprehension variable called ``cell`` holds one, unless it walks a list of the script's own summaries
        # (:func:`_fresh_summaries`): then it is not one inside that loop or comprehension, whatever the outer scope
        # makes of the name (the module body treats ``cell`` as a setting throughout).
        shadow: dict[int, set[str]] = {}
        bound: dict[int, set[str]] = {}  # names a loop or comprehension binds again as a setting there

        def shade(inner: list[ast.AST], drop: set[str], add: set[str]) -> None:
            for n in inner:
                shadow[id(n)] = (shadow.get(id(n), names) - drop) | add
                bound[id(n)] = (bound.get(id(n), set()) - drop) | add

        for node in nodes:
            if isinstance(node, ast.Assign) and (_carries(node.value, names, may) if provenance is not None
                                                 else _setting_like(node.value, names)):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id in SETTING_NAMES:
                if not _fresh_summaries(node.iter, nodes):
                    names.add(node.target.id)
        # Each loop or comprehension that binds the name sets it for its own nodes: dropped over the script's own
        # summaries, a setting holder over anything else. Outer ones come first (``nodes`` is in source order), so the
        # innermost binding wins.
        for node in nodes:
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id in SETTING_NAMES:
                fresh = _fresh_summaries(node.iter, nodes)
                inner = [n for stmt in (*node.body, *node.orelse) for n in ast.walk(stmt)]
                shade(inner, {node.target.id} if fresh else set(), set() if fresh else {node.target.id})
            elif isinstance(node, _COMPREHENSIONS):
                drop = {g.target.id for g in node.generators if isinstance(g.target, ast.Name)
                        and g.target.id in SETTING_NAMES and _fresh_summaries(g.iter, nodes)}
                add = {g.target.id for g in node.generators if isinstance(g.target, ast.Name)
                       and g.target.id in SETTING_NAMES} - drop
                if drop or add:
                    shade(list(ast.walk(node)), drop, add)
            # With a provenance: a name that holds a setting and is bound again by a loop or comprehension over
            # something that is not FI's cells holds that thing inside it (:func:`_rebound`).
            gone = _rebound(node, names, nodes, loops=not may) if provenance is not None else set()
            if gone:
                inner = ([n for stmt in (*node.body, *node.orelse) for n in ast.walk(stmt)] if isinstance(node, ast.For)
                         else list(ast.walk(node)))
                shade(inner, gone, set())
        # A name the function has, for certain, given something else than the cell no longer holds it (:func:`_given_other`),
        # where FI follows where the cell surely goes; not in the name rule, and not where a name stops holding the cell
        # only on proof (``may``): a name bound twice is never proof.
        other = _given_other(scope, names) if provenance is not None and not may else {}
        own = own_by.get(id(scope), {})  # also what the functions around it give a name it reads (a closure)
        for node in nodes:
            hit = _read_of(node, (shadow.get(id(node), names) - other.get(id(node), set())) | bound.get(id(node), set()))
            base = node.value if isinstance(node, ast.Subscript) else getattr(getattr(node, "func", None), "value", None)
            if hit is not None and isinstance(base, ast.Name) and hit[0] in own.get(base.id, set()):
                continue  # a name the code gives this copy itself (``clone = dict(cell, extra=1)``, ``clone["extra"]``)
            if hit is not None and hit[0] not in RECORD_FIELDS:
                found[id(node)] = (node, hit[0], hit[1])
    # A chain of fallbacks is one read: the default of one is another read, and ``a or b`` joins both.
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
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            ids = [id(v) for v in node.values if id(v) in found]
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
        first = found[members[0]][0]
        out.append((Read(script=script, line=int(getattr(first, "lineno", 0)), keys=keys, default=_text(last_default),
                         fallback=last_default is not None,
                         quiet=bool(set(keys) & tested) or not all(
                             isinstance(found[i][0], ast.Subscript) and i not in caught for i in members)),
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
        from . import optimise_search as _search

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
    for scope, names in _scopes(tree):
        names = set(names)
        label = getattr(scope, "name", "<module>")
        for node in sorted(_own_nodes(scope), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
            if isinstance(node, ast.Assign) and _setting_like(node.value, names):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
                continue
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
                continue
            keys: list[str] = []
            cur: ast.AST | None = _unwrap(node.value)
            default = ""
            while cur is not None:
                hit = _read_of(cur, names)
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


def _module_own(tree: ast.Module) -> frozenset[int]:
    """The ids of the reads, in the module body (or a lambda of it), of a name the module binds exactly once to a value
    made without the cell (no name that holds a setting under the name rule, no record cell) and never fills, empties or
    hands on to be changed (:func:`_stable`): a module's own ``settings = {"rate": 1}``, read as ``settings["rat"]``. The
    proof is the single binding: a name bound again, by any statement or by a function that writes it back with
    ``global``, is no proof."""
    held = _grown(tree, set(SETTING_NAMES), copies=False)
    parent: dict[int, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[id(child)] = node
    proven: dict[str, bool] = {}

    def own(name: str) -> bool:
        if name not in proven:
            got = _bindings(tree, name)
            value = getattr(parent.get(id(got[0])), "value", None) if len(got) == 1 else None
            proven[name] = (isinstance(got[0], ast.Name) and isinstance(parent.get(id(got[0])), (ast.Assign, ast.AnnAssign))
                            and value is not None and not any((isinstance(n, ast.Name) and n.id in held) or _is_record_get(n)
                                                              for n in ast.walk(value))
                            and _stable(tree, name, held)) if len(got) == 1 else False
        return proven[name]

    out: set[int] = set()
    for node in ast.walk(tree):
        base = node.value if isinstance(node, ast.Subscript) else getattr(getattr(node, "func", None), "value", None)
        if not (isinstance(node, (ast.Subscript, ast.Call)) and isinstance(base, ast.Name)):
            continue
        up = parent.get(id(node))
        while up is not None and not isinstance(up, _FUNCTIONS):
            up = parent.get(id(up))
        if (up is None or (isinstance(up, ast.Lambda) and base.id not in _params(up) and parent.get(id(up)) is not None
                           and _enclosing_function(up, parent) is None)) and own(base.id):
            out.add(id(node))
    return frozenset(out)


def _enclosing_function(node: ast.AST, parent: dict[int, ast.AST]) -> ast.AST | None:
    up = parent.get(id(node))
    while up is not None and not isinstance(up, _FUNCTIONS):
        up = parent.get(id(up))
    return up


def problems(files: dict[str, str], protocol: dict[str, Any] | None, design: dict[str, Any] | None = None) -> list[Read]:
    """The reads, in ``files`` (``{script name: text}``), of a setting the study does not have, and each number of runs per
    setting a script fixes that the protocol sets otherwise. Nothing about the first when the plan has no grid (there is
    nothing to compare with)."""
    out: list[Read] = []
    planned = _planned_runs(protocol)
    if planned is not None and any(re.search(r"^\s*def\s+run_trial\s*\(", text, re.MULTILINE) for text in files.values()):
        for script, text in files.items():
            out.extend(counts(text, script, planned))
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
    # The name rule's reads are the start: FI drops one only when its own trace says the dict read is not FI's cell, and
    # it adds the reads of its cell the name rule misses (a parameter not named like a setting).
    surely = _provenance(trees)  # where the cell surely goes: the reads FI adds
    maybe = _provenance(trees, may=True)  # where it may go: whether a read of the name rule is FI's cell
    for script, tree in trees.items():
        named = _reads_of(tree, script, None)
        cell_nodes = frozenset().union(*(nodes for _r, nodes in _reads_of(tree, script, maybe)))
        named_nodes = frozenset().union(*(nodes for _r, nodes in named))
        judged = [(r, bool(nodes & cell_nodes), nodes) for r, nodes in named]
        judged += [(r, True, nodes) for r, nodes in _reads_of(tree, script, surely) if not nodes & named_nodes]
        own = _module_own(tree)
        for r, of_the_cell, nodes in sorted(judged, key=lambda x: (x[0].line, x[0].keys)):
            # An exception, said plainly: a dict FI cannot trace to its cell (the code's own, or one handed over in a way
            # not followed) is still judged when it is named cell / setting / settings and the name read is spelt like a
            # setting the study varies, so a copy carrying the cell's values under a misspelt name is caught. It is the
            # name rule kept for those names only; the same dict under any other name is not judged, nor a name the
            # module binds once to a dict of its own and never fills (:func:`_module_own`).
            # Nor is a read that cannot be answered in silence: ``settings["spacing"]`` of such a dict stops the run when the
            # name is not there, and a run that passes shows it is; only ``.get`` or a guard (:func:`_guards`) can hide it.
            if not of_the_cell and (not r.quiet or not any(_alike(k, axes) for k in r.keys) or nodes <= own):
                continue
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
