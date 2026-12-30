"""What a study's program says in words about its own results, for the reader of the results and for the writer.

A program prints sentences beside its numbers in ``RESULT_JSON``: how a trial was started where the plan's way was not
possible, that a count is a mean over some of the trials, that a state on the edge of a bin is counted twice. They are
the only place where a difference between the plan's method and what was run is said by the code that knows it. They sat
at the end of a results text that is cut to a length, and the writer was never given that text at all, so a paper could
describe the plan's method where the program had said it did something else. They are collected here from the whole
result, by what they are (a string of several words), not by the name of the key that holds them.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterator

#: A string of fewer words is a label or a name, not a sentence about the results.
MIN_WORDS = 8
#: Where the prompts that write the program ask for its sentences: what is there is one, however short.
NOTES_KEYS = ("note", "notes")
#: What one prompt is given at most, in characters.
MAX_CHARS = 8_000
#: What FI itself adds to a result (its own record of a search): said to the writer elsewhere.
FI_KEYS = ("fi_",)

_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _sentences(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(value, dict):
        for key, inner in value.items():
            if not str(key).startswith(FI_KEYS):
                yield from _sentences(inner, (*path, str(key)))
    elif isinstance(value, (list, tuple)):
        for inner in value:
            yield from _sentences(inner, path)
    elif isinstance(value, str):
        text = " ".join(value.split())
        if len(text.split()) >= (2 if path and path[-1].lower() in NOTES_KEYS else MIN_WORDS):
            yield path, text


def collect(result: Any, max_chars: int = MAX_CHARS) -> tuple[list[str], int]:
    """The sentences of ``result``, those nearest the top first, and how many were left out for length. A sentence said of
    many settings with only its numbers changed is given once, with how often it is said."""
    found = sorted(_sentences(result), key=lambda item: len(item[0]))  # stable: the program's order within a level
    said = {text: None for _path, text in found}  # each sentence once
    alike = Counter(_NUMBER.sub("#", text) for text in said)
    out: list[str] = []
    seen: set[str] = set()
    used = left_out = 0
    for path, text in found:
        key = _NUMBER.sub("#", text)
        if key in seen:
            continue
        seen.add(key)
        line = text if not path or path[-1].lower() in NOTES_KEYS and len(path) == 1 else f"{' / '.join(path)}: {text}"
        if alike[key] > 1:
            line += f" (said {alike[key] - 1} more time(s) with other numbers)"
        if used + len(line) > max_chars:
            left_out += 1
            continue
        out.append(line)
        used += len(line)
    return out, left_out


def _listed(result: Any) -> str:
    lines, left_out = collect(result)
    text = "\n".join(f"- {line}" for line in lines)
    return text + (f"\n- ({left_out} more, left out for length)" if left_out else "") if text else ""


def by_id(result: Any) -> dict[str, str]:
    """``{id: sentence}`` of what the program says: what the reading of the finished paper names a sentence by."""
    return {f"N{n}": line for n, line in enumerate(collect(result)[0], 1)}


def for_analysis(result: Any) -> str:
    """The block set before the results the analysis reads; "" when the program says nothing in words."""
    listed = _listed(result)
    return ("What the program itself says about these results (read a number by what is said of it here, not by what its name "
            f"suggests):\n{listed}\n\n") if listed else ""


def for_checker(result: Any) -> str:
    """The block the check of the paper's claims is given; "" when the program says nothing in words."""
    listed = _listed(result)
    return ("WHAT THE PROGRAM SAYS ABOUT ITS OWN RESULTS (printed by the code beside its numbers: a claim that says the "
            f"study did something in another way than a sentence here is contradicted):\n{listed}") if listed else ""


def for_writer(result: Any) -> str:
    """The block the writer is given; "" when the program says nothing in words."""
    listed = _listed(result)
    if not listed:
        return ""
    return (
        "### What the program says about its own results\n\n"
        "The program that ran the study printed these sentences beside its numbers. They were written into the code before "
        "any result was known: they say how the study was done and how its numbers are made, and none of them is evidence "
        "for what it found. Where one says that something was done "
        "in another way than the design describes (how a run was started, what a number is a mean over, what is counted "
        "twice, which cases were left out), the paper describes what was done: say it in plain words in the method, "
        "where that step is described, and again in half a sentence where a result that depends on it is given. Where one "
        "says how far a result can be trusted or what it does not show, claim no more than that. One that says what a "
        "number means (that near values are the same thing, that a gap is only noise) is the code author's reading and is "
        "not shown: write the numbers and that the study does not decide the question, never the reading as an answer. "
        "Leave out one that has no bearing on anything in the paper. Give each as a fact of the study, never as what a "
        "program or a note says, and copy no name from the code."
        f"\n\n{listed}"
    )
