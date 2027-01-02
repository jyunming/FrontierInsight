"""The build note: what a specialist of the field would tell the one who draws the picture of the thing studied, before the
first line, and what a second one later holds the picture against.

One question to a model (``agents/setup_schematic_note.md``) gets the study's text and,
for this note alone, the plan's own formulas, constants and words (:func:`more`). It says which way each thing goes at the
study's numbers, how the things are built, where each quantity is measured, which names mislead or are the study's own (with
the plain words a picture carries instead) and where the text contradicts itself. The one who draws and the readers get it as
numbered lines (:func:`text`), never its formulas. It is made before there is a picture, so it cannot excuse one.

No call is made here: ``core/setup_schematic.py`` asks."""

from __future__ import annotations

import json
import re
from typing import Any

from .drawing.words import COINED, found
from .setup_schematic_facts import plan_of

PROMPT = "setup_schematic_note"
#: The parts of a note, with the heading each has in its text.
HEADS = (("ways", "Where things go, and what happens at the numbers of the study"), ("things", "How the things are built"),
         ("marks", "Where each quantity is measured"), ("names", "Names that mislead, things without a body"))
#: Where a line says it comes from.
_FROM = ("text", "calculated", "field")
#: The words of the plan's own prose the writer of the note gets.
WORDS = 1300


def parse(reply: str | None) -> dict[str, Any] | None:
    """The JSON object of an answer: from its first brace to its last."""
    s = reply or ""
    a, b = s.find("{"), s.rfind("}")
    try:
        d = json.loads(s[a:b + 1])
        return d if isinstance(d, dict) else None
    except ValueError:
        return None


def more(folder: Any, protocol: dict[str, Any] | None = None) -> str:
    """The plan's formulas with where they come from, its constants, what it varies and keeps, and its method in its own words:
    no expected outcome, no result."""
    src = plan_of(folder, protocol)
    p, d, out = src["protocol"], src["design"], []
    model = p.get("model") if isinstance(p.get("model"), dict) else {}
    formulas = [f"- {e['formula']}" + (f"  ({e['derivation']})" if e.get("derivation") else "")
                for e in model.get("equations") or [] if isinstance(e, dict) and e.get("formula")]
    if formulas:
        out.append("# The formulas of its plan\n" + "\n".join(formulas))
    varied = d.get("variables") if isinstance(d.get("variables"), dict) else {}
    for key, head in (("independent", "What its plan varies"), ("controls", "What its plan keeps the same")):
        if said := varied.get(key):
            out.append(f"# {head}\n" + "\n".join(f"- {q}" for q in (said if isinstance(said, list) else [said])))
    if isinstance(p.get("constants"), dict) and p["constants"]:
        out.append("# The constants of its plan\n" + "; ".join(f"{k} = {v}" for k, v in p["constants"].items() if not isinstance(v, (dict, list))))
    if isinstance(p.get("definitions"), dict):
        out.append("# The definitions of its plan\n" + "\n".join(f"- {k}: {v}" for k, v in p["definitions"].items() if isinstance(v, str)))
    said = " ".join(str(src["order"].get("scope") or src["topic"]).split()) + "\n" + " ".join(str(d.get("method") or "").split())
    w = said.split(" ")
    out.append("# The plan in its own words (orders to the author and ways of computing are in it too)\n" + " ".join(w[:WORDS])
               + (" (the rest is left out)" if len(w) > WORDS else ""))
    return "\n\n".join(out) + "\n"


def without_reasons(more_of_it: str) -> str:
    """:func:`more` without what the plan says behind a formula of where it comes from: that is reworded often while the plan is
    checked, and no picture changes with it."""
    return re.sub(r"(?m)^(- .+?)  \(.*\)$", r"\1", more_of_it)


def _one(v: Any) -> str:
    return " ".join(str(v or "").split())


def taken(reply: str | None, facts: str) -> tuple[dict[str, list[dict[str, str]]] | None, str]:
    """``(the note, "")``, or ``(None, what its answer lacks)``. A name counts as the study's own, and a sentence as contradicted,
    only when FI finds it in the text."""
    d = parse(reply)
    if d is None or not all(isinstance(d.get(k), list) for k, _ in HEADS):
        return None, "no JSON object with ways, things, marks, names"
    note: dict[str, list[dict[str, str]]] = {}
    for part, _ in HEADS:
        note[part] = []
        for q in d[part]:
            if not isinstance(q, dict) or not (q.get("says") or part == "names" and q.get("instead")):
                continue
            source = str(q.get("from")).strip().lower()
            line = {"about": str(q.get("about") or ""), "says": _one(q.get("says")), "from": source if source in _FROM else "field"}
            if q.get("calc"):
                line["calc"] = str(q["calc"])
            code = str(q.get("code") or "").strip()
            if part == "names" and q.get("instead") and len(code) > 1 and all(found(w, facts) for w in code.split()):
                line |= {"code": code, "instead": _one(q["instead"])}
            note[part].append(line)
    if not note["ways"] + note["things"]:
        return None, "an empty note"
    note["conflicts"] = [{k: _one(q.get(k)) for k in ("false", "right", "why")} for q in d.get("conflicts") or []
                         if isinstance(q, dict) and q.get("right") and found(str(q.get("false")).strip('" '), facts)]
    return note, ""


def judge(reply: str | None, facts: str) -> dict[str, Any]:
    """The answer as ``setup_schematic_read.answered`` takes it: ``void`` is what it lacks, ``note`` the note."""
    note, why = taken(reply, facts)
    return dict(void=why or None, note=note)


def lines(note: dict[str, Any]) -> list[tuple[int, str]]:
    """``[(number, line)]`` in the order of the note; the contradictions of the text come last."""
    rows = [q for k, _ in HEADS for q in note[k]]
    said = [(f"{q['code']}{COINED}{q['instead']}\". " if q.get("code") else f"{q['about']}: ")
            + f"{q['says']} [{q['from']}{': ' + q['calc'] if q.get('calc') else ''}]" for q in rows]
    said += [f"The text says \"{q['false']}\". This does not hold: {q['right']} [{q['why']}]" for q in note["conflicts"]]
    return list(enumerate(said, 1))


def text(note: dict[str, Any]) -> str:
    """The note as the one who draws and the readers get it."""
    rows, out, at = lines(note), [], 0
    for key, head in (*HEADS, ("conflicts", "Where the text contradicts itself: the second half of each line holds")):
        here = rows[at:at + len(note[key])]
        at += len(here)
        if here:
            out.append(f"## {head}\n" + "\n".join(f"{i}. {t}" for i, t in here))
    return "\n\n".join(out) + "\n"


__all__ = ["HEADS", "PROMPT", "judge", "lines", "more", "parse", "taken", "text", "without_reasons"]
