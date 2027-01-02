"""What changed in the plan since the coding agent was given it.

The agent's task holds the plan as it was when the first code was written, and the agent is told to work from that alone. FI can
complete or correct the plan later (a part it contradicts itself in, a definition a check needs), and the code is then judged
against a plan its writer never saw. So FI keeps the plan the agent knows (``.fi/plan_the_agent_knows.json``), holds it against
the plan as it is at every round, and gives the agent each part that changed, as it was and as it is now. The plan is compared
as the agent may see it: without the values FI checks the code against.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

KNOWN = Path(".fi") / "plan_the_agent_knows.json"

#: The fields that name an entry of a list, so that one put in front of it does not make every later entry look changed.
_NAMES = ("name", "id", "key", "metric", "title", "label")
#: A longer part is shown only where it differs, with so much around it; and at most so much of all parts in one request.
PART_CHARS, AROUND, ALL_CHARS = 3000, 300, 24000

INTRO = ("The plan changed after you were given it. FI's checks, the other model that reads your code and the paper hold the code to "
         "the plan as it is now. Each part that changed is below, as it was and as it is now. Bring the code in line with it "
         "wherever it is used (the simulation, the analysis, the tables and the figures). Where the code already does what the "
         "part now says, change nothing.")


def parts(design: Any, at: str = "") -> dict[str, str]:
    """Every value of the plan by its place in it (``protocol > metrics > error > estimand``)."""
    if isinstance(design, dict):
        rows = [(str(k), v) for k, v in design.items()]
    elif isinstance(design, list) and any(isinstance(v, (dict, list)) for v in design):
        rows, used = [], set()
        for n, v in enumerate(design, 1):
            name = next((str(v[k]) for k in _NAMES if isinstance(v.get(k), str) and v[k].strip()), "") if isinstance(v, dict) else ""
            name = name if name and name not in used else f"{name} ({n})".strip()
            used.add(name)
            rows.append((name, v))
    else:
        said = design if isinstance(design, str) else json.dumps(design, ensure_ascii=False, default=str)
        return {at: " ".join(said.split())}
    out: dict[str, str] = {}
    for k, v in rows:
        out.update(parts(v, f"{at} > {k}" if at else k))
    return out


def changes(known: dict[str, str], now: dict[str, str]) -> list[tuple[str, str | None, str | None]]:
    """``(the part, as it was, as it is)`` for each that differs, in the plan's order; ``None`` where there was or is none."""
    return [(k, known.get(k), now.get(k)) for k in [*now, *(k for k in known if k not in now)] if known.get(k) != now.get(k)]


def _about(text: str | None, other: str | None) -> str:
    """``text`` as it is shown beside ``other``: whole, or of a long one what differs, with some words around it."""
    if text is None:
        return "(not there)"
    if max(len(text), len(other or "")) <= PART_CHARS or other is None:
        return text
    start = len(os.path.commonprefix([text, other]))
    end = len(os.path.commonprefix([text[start:][::-1], other[start:][::-1]]))
    first, last = max(0, start - AROUND), min(len(text), len(text) - end + AROUND)
    return ("(...) " if first else "") + text[first:last] + (" (...)" if last < len(text) else "")


def told(changed: list[tuple[str, str | None, str | None]]) -> tuple[str, list[str]]:
    """The changes as the agent is given them (``""`` when there are none), and the parts that are told in it: with more than
    fit, the rest is for the next round."""
    lines: list[str] = []
    size = 0
    for part, was, now in changed:
        line = f"- {part}\n  was: {_about(was, now)}\n  is now: {_about(now, was)}"
        if lines and size + len(line) > ALL_CHARS:
            break
        lines.append(line)
        size += len(line)
    parts_told = [part for part, _, _ in changed[:len(lines)]]
    if len(lines) < len(changed):
        lines.append(f"- {len(changed) - len(lines)} more parts changed; you are given them next.")
    return (INTRO + "\n\n" + "\n".join(lines) if lines else ""), parts_told


def load(quest_root: Path | str) -> dict[str, Any]:
    """The plan the agent knows: ``{"task": whose task it was given with, "parts": ...}``; empty when none was kept."""
    try:
        kept = json.loads((Path(quest_root) / KNOWN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return kept if isinstance(kept, dict) and isinstance(kept.get("parts"), dict) else {}


def save(quest_root: Path | str, now: dict[str, str], task: str) -> None:
    path = Path(quest_root) / KNOWN
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task": task, "parts": now}, ensure_ascii=False, indent=1), encoding="utf-8")


__all__ = ["KNOWN", "changes", "load", "parts", "save", "told"]
