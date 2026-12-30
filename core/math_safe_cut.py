r"""Cutting a text short without cutting inside a LaTeX math span.

A caption or a quoted sentence that FI shortens is typeset later; a cut that leaves a ``$`` (or ``\(``) open makes
the whole paper fail to typeset. :func:`head_before_math` is the one place that rule lives; callers add their own
ending ("...") and their own word-boundary rule on top of it.
"""
from __future__ import annotations

import re
from collections.abc import Callable

#: A placeholder of FI's (``{{v:rate @ load=2}}``, ``{{run_time}}``); after a LaTeX command, ``_`` or ``^`` it is an argument.
_PLACEHOLDER = re.compile(r"(\\[A-Za-z]+|[_^])?\{\{\s*([A-Za-z_]\w*(?:\s*:[^{}]*)?)\s*\}\}")


def no_placeholder(text: str) -> str:
    r"""``text`` with the braces of each placeholder taken off, so a quoted sentence is never filled in. The braces of a
    formula stay (``$z_{\text{a}}$`` ends in two): taking those out leaves a formula that does not typeset."""
    return _PLACEHOLDER.sub(lambda m: m.group(0) if m.group(1) else m.group(2), text)


def _spans(text: str) -> list[tuple[int, int | None]]:
    r"""The math spans of ``text`` as ``(start, end)``; ``end`` is None for a span never closed. ``\$`` is not a delimiter."""
    out: list[tuple[int, int | None]] = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("\\(", i):
            j = text.find("\\)", i + 2)
            out.append((i, None if j < 0 else j + 2))
            i = n if j < 0 else j + 2
        elif text[i] == "\\":
            i += 2
        elif text[i] == "$":
            delim = "$$" if text.startswith("$$", i) else "$"
            j = i + len(delim)
            while j < n and not text.startswith(delim, j):
                j += 2 if text[j] == "\\" else 1
            out.append((i, None if j >= n else j + len(delim)))
            i = n if j >= n else j + len(delim)
        else:
            i += 1
    return out


def outside_math(text: str, change: Callable[[str], str]) -> str:
    r"""``text`` with ``change`` applied to each part that is in no math span. A ``$`` or ``\(`` that is never closed opens
    no formula: it is text, and the formulas after it are still found."""
    out: list[str] = []
    done = start = 0  # what is before ``done`` is in ``out``; the text from there on is read from ``start``
    while True:
        span = next(((a + start, b if b is None else b + start) for a, b in _spans(text[start:])), None)
        if span is None:
            return "".join([*out, change(text[done:])])
        if span[1] is None:
            start = span[0] + 1
            continue
        out += [change(text[done:span[0]]), text[span[0]:span[1]]]
        done = start = span[1]


def head_before_math(text: str, end: int) -> str:
    """``text[:end]``, unless that ends inside a math span: then the text up to just before the span's opening
    delimiter (right-stripped), or, when nothing with a letter or digit would be left, up to the span's closing
    delimiter. Text without math is returned exactly as ``text[:end]``."""
    head = text[:end]
    if "$" not in head and "\\(" not in head:
        return head
    for start, stop in _spans(text):
        if start >= end:
            break
        if stop is None or stop > end:
            before = text[:start].rstrip()
            if any(c.isalnum() for c in before) or stop is None:
                return before if stop is not None else head
            return text[:stop]
    return head


_CLOSER = {"(": ")", "[": "]", "{": "}"}


def closers_left_open(text: str) -> str:
    r"""The closing brackets, innermost first, of the brackets ``text`` opens outside math and never closes (``""`` when
    it closes them all). A bracket inside a math span or escaped (``\{``) is the formula's, not the text's."""
    in_math = [(a, len(text) if b is None else b) for a, b in _spans(text)]
    still: list[str] = []
    i = 0
    while i < len(text):
        span = next((b for a, b in in_math if a == i), None)
        if span is not None:
            i = span
            continue
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c in _CLOSER:
            still.append(_CLOSER[c])
        elif c in ")]}" and still:
            still.pop()
        i += 1
    return "".join(reversed(still))

