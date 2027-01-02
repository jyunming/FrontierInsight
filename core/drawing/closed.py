"""The closed form of a scene file: what it may say, held before anything runs.

``closed_form(text)`` lists what is outside it (an import, a name or attribute that is not in the guide, a keyword that
switches a check off, ...); ``picture_part(text)`` is the file without its page and words, to tell whether a render can be
used again. The names come from ``names.py``, the one source for this file, the runners and the guide."""
import ast

from .names import ATTRIBUTES, NO_KEYWORD, PLAIN

OK = (ast.Module, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr, ast.FunctionDef, ast.Return, ast.For, ast.If, ast.With, ast.withitem, ast.Expr, ast.Pass, ast.Break, ast.Continue,
      ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.JoinedStr, ast.FormattedValue,
      ast.Constant, ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice, ast.Name, ast.Tuple, ast.List, ast.Dict, ast.Set, ast.Starred, ast.Lambda, ast.arguments, ast.arg,
      ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context)
GIVEN = {"V", "View", "math", "True", "False", "None"}
MUST = ("V", "scene", "page", "WORDS", "SAYS", "CAPTION")


def harmless(n):
    return (isinstance(n, ast.Import) and [(a.name, a.asname) for a in n.names] == [("math", None)]
            or isinstance(n, ast.ImportFrom) and n.module == "view" and not n.level and [(a.name, a.asname) for a in n.names] == [("View", None)])


def tree_of(text):
    t = ast.parse(text)
    t.body = [n for n in t.body if not harmless(n)]
    return t


def closed_form(text, must=MUST):
    try:
        t = tree_of(text)
    except (SyntaxError, ValueError, RecursionError) as e:
        return [f"the file is not readable Python: line {getattr(e, 'lineno', '?')}: {getattr(e, 'msg', e)}"]
    bad, made = [], set(GIVEN) | set(PLAIN)
    for n in ast.walk(t):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            made.add(n.id)
        elif isinstance(n, ast.FunctionDef):
            made.add(n.name)
        elif isinstance(n, ast.arg):
            made.add(n.arg)
    say = lambda n, s: bad.append(f"line {getattr(n, 'lineno', '?')}: {s}")
    for n in ast.walk(t):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            say(n, "no import: V is made with View(...), math is there, nothing else can be used")
            continue
        if not isinstance(n, OK):
            say(n, f"{type(n).__name__.lower()} cannot be used in a scene file")
            continue
        if isinstance(n, ast.FunctionDef) and n.decorator_list:
            say(n, "no decorator")
        if isinstance(n, ast.Name):
            if n.id.startswith("_"):
                say(n, f"the name {n.id!r} starts with an underscore: use another name")
            elif isinstance(n.ctx, ast.Load) and n.id not in made:
                say(n, f"the name {n.id!r} does not exist here; there are only: {', '.join(PLAIN)}, math, View, V and what the file makes itself")
        if isinstance(n, (ast.arg, ast.FunctionDef)) and (n.arg if isinstance(n, ast.arg) else n.name).startswith("_"):
            say(n, "a name starts with an underscore: use another name")
        if isinstance(n, ast.Attribute):
            if n.attr not in ATTRIBUTES:
                say(n, f".{n.attr} is not in the list of this guide and cannot be used")
            elif not isinstance(n.ctx, ast.Load):
                say(n, f"nothing can be written into .{n.attr}")
        if isinstance(n, ast.Call):
            kind = next((k.value for k in n.keywords if k.arg == "kind"), n.args[2] if len(n.args) > 2 and not any(isinstance(a, ast.Starred) for a in n.args[:3]) else None)
            step = isinstance(kind, ast.Constant) and kind.value == "step"
            for k in n.keywords:
                if k.arg is None:
                    say(n, "write the named arguments of a call out, no **")
                elif k.arg in NO_KEYWORD:
                    say(n, f"{k.arg}= cannot be used")
                elif k.arg == "free" and not step:
                    say(n, 'free= is only for the grey arrow kind="step" between two pictures: every other arrow names the thing it starts on or ends on')
    top = {q.id for n in t.body for q in ast.walk(n) if isinstance(q, ast.Name) and isinstance(q.ctx, ast.Store)} | {n.name for n in t.body if isinstance(n, ast.FunctionDef)}
    bad += [f"the file has no {q}" for q in must if q not in top]
    return sorted(set(bad), key=lambda s: (int((s.split(":")[0].split() + ["0"])[1]) if s.startswith("line ") and s.split(":")[0].split()[1].isdigit() else 0, s))


def picture_part(text):
    """The file without page, WORDS, SAYS, CAPTION: when it is the same, the last render is used again."""
    t = tree_of(text)
    t.body = [n for n in t.body if not (isinstance(n, ast.FunctionDef) and n.name == "page")
              and not (isinstance(n, ast.Assign) and all(isinstance(q, ast.Name) and q.id in ("WORDS", "SAYS", "CAPTION") for q in n.targets))]
    return ast.dump(t)
