"""Runs the text of a scene file with only the names of the closed form. Any error comes back as one line for the writer."""
import ast
import builtins
import math
import traceback
from types import SimpleNamespace
from names import PLAIN
from view import View


def load(path):
    text = open(path, encoding="utf-8").read()
    t = ast.parse(text)
    t.body = [n for n in t.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    space = {"__builtins__": {k: getattr(builtins, k) for k in PLAIN}, "View": View, "math": math, "__name__": "scene_file"}
    exec(compile(t, "scene file", "exec"), space)
    return SimpleNamespace(**{k: v for k, v in space.items() if not k.startswith("_")})


def said(e):
    """The last line of an error, with the line of the scene file it came from."""
    at = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "scene file"]
    s = str(e).strip().splitlines()
    return (f"line {at[-1]}: " if at else "") + ("" if isinstance(e, SystemExit) else type(e).__name__ + ": ") + (s[-1] if s else "no message")
