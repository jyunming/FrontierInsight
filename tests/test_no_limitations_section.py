"""A paper has no separate Limitations section unless the topic or the venue asks for one: a caveat stands beside the
result it bounds, or in the Discussion. So the writer's prompt does not ask for the section, and no note FI gives the
writer tells it to say something "in the limitations"."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_IN_THE_LIMITATIONS = re.compile(r"\bin\s+(?:the|its|your)\s+(?:own\s+)?limitations\b|\bthe\s+limitations\s+(?:say|section)\b", re.I)


def test_the_writer_prompt_asks_for_no_limitations_section() -> None:
    text = (ROOT / "agents" / "write.md").read_text(encoding="utf-8")
    assert re.search(r"No separate Limitations section", text)
    assert not re.search(r"explicit\s+Limitations\s+section", text, re.I)
    assert "**Limitations**" not in text and not re.search(r"^- \*\*Limitations\*\*", text, re.M)


def _docstring_nodes(tree: ast.AST) -> set[int]:
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                out.add(id(body[0].value))
    return out


def test_no_note_for_the_writer_says_in_the_limitations() -> None:
    hits: list[str] = []
    for path in sorted((ROOT / "core").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
                if _IN_THE_LIMITATIONS.search(node.value):
                    hits.append(f"{path.name}:{node.lineno}: {node.value[:80]!r}")
    # a string split over two literals ("in the " "limitations") is joined by the parser, so it is caught above
    assert not hits, "a note for the writer still sends a caveat to a Limitations section:\n" + "\n".join(hits)


#: Prompts whose answer is not the paper (a talk, a poster, the analyst's own JSON).
_NOT_THE_PAPER = {"slides.md", "poster.md", "speech.md", "analyze.md", "data_load.md"}


def test_no_prompt_about_the_paper_asks_for_the_section() -> None:
    ask = re.compile(r"\b(?:write|add|include|have|needs?|with)\s+(?:a|an|its|the)\s+(?:\w+\s+)?\**limitations\**\s+section", re.I)
    hits = [f"{p.name}: {m.group(0)}" for p in sorted((ROOT / "agents").glob("*.md")) if p.name not in _NOT_THE_PAPER
            for m in ask.finditer(p.read_text(encoding="utf-8"))]
    hits += [f"{p.name}: {m.group(0)}" for p in sorted((ROOT / "agents").glob("*.md")) if p.name not in _NOT_THE_PAPER
             for m in _IN_THE_LIMITATIONS.finditer(p.read_text(encoding="utf-8"))]
    assert not hits, hits
