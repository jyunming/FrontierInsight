"""How a commissioned study is split into parts before its plan is written (``.fi/breakdown.json``).

Before the plan's one large call, FI holds a breakdown of the study: each part's job, its inputs and exactly where each
is written, its output, how its result is checked before anything uses it, its share of the study's hours, its
priority and the order in which parts are dropped when time runs short. A commission that carries a top-level
``breakdown`` gives it (used as given, after :func:`read`); otherwise ONE model call (``agents/breakdown.md``, node
:data:`NODE`) writes it in the same shape. It is shown to the plan's model as a block (:func:`plan_block`) and listed in
plan.md (:func:`plan_lines`).

The shape, one entry per part: ``id``, ``does``, ``kind`` (one of :data:`KINDS`), ``inputs`` (each ``what``, ``from``:
``commission.<field>``, ``task brief``, a source file's name or another part's id, and ``passage``: the words at that
place, required for a ``reference`` part), ``output``, ``check``, ``share`` (a fraction of the commission's
``limits.hours``; the shares may add up to less than 1, never more), ``priority`` (1 is first), ``drop`` (the order in
which the part is dropped when time is short, 1 first; ``null`` or ``never``: never dropped). A ``search`` part adds
``objective`` (the raw quantity: not floored, capped or rounded) and ``varies_check`` (how the objective is shown to
change across designs before the search starts); a ``limit`` or ``finite`` part adds ``compares_with`` (``id``,
``expect``). Other keys (``starts``, ``baseline``) are not part of the shape and are left out.

Reading is lenient: a part that cannot be used is left out with a note; a field that cannot be used is left empty with a
note; shares that add up to more than 1 are scaled down with a note. Nothing here stops a study. Each input's passage is
looked for in the text it names with the quote check a commission's known value passes (:func:`check_passages`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

#: The file in ``.fi/`` that holds the breakdown, and the call's node.
FILE = "breakdown.json"
NODE = "breakdown"
#: plan.md's section.
HEADING = "How the study is split"
KINDS = ("reference", "build", "check", "search", "limit", "finite", "report")
SOURCES = ("commission", "model")
_NEVER = ("never", "none", "null", "")


def _text(v: Any) -> str:
    return " ".join(v.split()) if isinstance(v, str) else ""


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _whole(v: Any) -> int | None:
    """``v`` as a whole number of 1 or more (``2``, ``2.0``, ``"2"``), else None."""
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v.strip())
    if _number(v) and float(v).is_integer() and v >= 1:
        return int(v)
    return None


def _inputs(raw: Any, who: str, kind: str, notes: list[str]) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        notes.append(f"the inputs of {who} are not a list; FI left them out")
        return []
    out = []
    for j, one in enumerate(raw, 1):
        if not isinstance(one, dict) or not _text(one.get("what")):
            notes.append(f"input {j} of {who} names no `what`; FI left it out")
            continue
        entry = {"what": _text(one["what"]), "from": _text(one.get("from")), "passage": _text(one.get("passage"))}
        if not entry["from"]:
            notes.append(f"the input {entry['what']!r} of {who} does not say where it is written (`from`)")
        if kind == "reference" and not entry["passage"]:
            notes.append(f"the input {entry['what']!r} of the reference part {who} gives no `passage` (the source's words)")
        out.append(entry)
    return out


def _compares(raw: Any, who: str, notes: list[str]) -> list[dict[str, str]]:
    if raw is None:
        return []
    rows = raw if isinstance(raw, list) else [raw]
    out = []
    for one in rows:
        if isinstance(one, dict) and _text(str(one.get("id") or "")):
            out.append({"id": _text(str(one["id"])), "expect": _text(one.get("expect"))})
        else:
            notes.append(f"a comparison of {who} names no part (`id`); FI left it out")
    return out


def read(value: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """``(parts, notes)``: the parts of a breakdown that can be used, each in the shape above, and one plain sentence for
    each part or field left out or changed. A value that is not a list gives no parts."""
    if not isinstance(value, list):
        return [], ["the breakdown is not a list of parts; FI did not use it"]
    items: list[dict[str, Any]] = []
    notes: list[str] = []
    seen: set[str] = set()
    for i, raw in enumerate(value, 1):
        if not isinstance(raw, dict):
            notes.append(f"part {i} of the breakdown is not a set of named keys; FI left it out")
            continue
        pid = _text(str(raw.get("id"))) if raw.get("id") is not None and not isinstance(raw.get("id"), (dict, list)) else ""
        who = f"part {pid!r}" if pid else f"part {i}"
        kind = _text(raw.get("kind")).lower()
        if not pid:
            notes.append(f"part {i} of the breakdown has no `id`; FI left it out")
            continue
        if pid in seen:
            notes.append(f"{who} is named twice in the breakdown; FI kept the first")
            continue
        if kind not in KINDS:
            notes.append(f"{who} is of kind {raw.get('kind')!r}, which is not one of {', '.join(KINDS)}; FI left it out")
            continue
        if not _text(raw.get("does")):
            notes.append(f"{who} does not say what it does (`does`); FI left it out")
            continue
        seen.add(pid)
        item: dict[str, Any] = {"id": pid, "does": _text(raw["does"]), "kind": kind,
                                "inputs": _inputs(raw.get("inputs"), who, kind, notes),
                                "output": _text(raw.get("output")), "check": _text(raw.get("check"))}
        share = raw.get("share")
        if share is None:
            item["share"] = None
        elif not _number(share) or share < 0:
            notes.append(f"the share of {who} ({share!r}) is not a fraction of the study's hours; FI left it empty")
            item["share"] = None
        elif share > 1:
            notes.append(f"the share of {who} ({share:g}) is more than the study's hours; FI took it as 1")
            item["share"] = 1.0
        else:
            item["share"] = float(share)
        priority = raw.get("priority")
        item["priority"] = _whole(priority)
        if priority is not None and item["priority"] is None:
            notes.append(f"the priority of {who} ({priority!r}) is not a whole number of 1 or more; FI left it empty")
        drop = raw.get("drop")
        item["drop"] = None if isinstance(drop, str) and drop.strip().lower() in _NEVER else _whole(drop)
        if drop is not None and item["drop"] is None and not (isinstance(drop, str) and drop.strip().lower() in _NEVER):
            notes.append(f"the drop order of {who} ({drop!r}) is not a whole number of 1 or more or `never`; FI took it "
                         "as never dropped")
        if kind == "search":
            item["objective"] = _text(raw.get("objective"))
            item["varies_check"] = _text(raw.get("varies_check"))
            if not item["objective"]:
                notes.append(f"the search {who} does not name its objective (the raw quantity it searches)")
            if not item["varies_check"]:
                notes.append(f"the search {who} does not say how its objective is shown to change across designs before "
                             "the search starts (`varies_check`)")
        if kind in ("limit", "finite"):
            item["compares_with"] = _compares(raw.get("compares_with"), who, notes)
        items.append(item)
    ids = {it["id"] for it in items}
    for it in items:
        for c in it.get("compares_with") or []:
            if c["id"] not in ids:
                notes.append(f"part {it['id']!r} is compared with {c['id']!r}, which is not a part of the breakdown")
    total = sum(it["share"] for it in items if it["share"] is not None)
    if total > 1 + 1e-9:
        for it in items:
            if it["share"] is not None:
                it["share"] = it["share"] / total
        notes.append(f"the parts' shares added up to {total:.2g} of the study's hours; FI scaled each down so that they "
                     "add up to 1")
    return items, notes


def from_commission(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]] | None:
    """The commission's own breakdown, read (:func:`read`); ``None`` when it gives none (no key, or an empty list)."""
    value = data.get("breakdown") if isinstance(data, dict) else None
    if value is None or value == []:
        return None
    return read(value)


def from_reply(obj: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """The breakdown in a model's parsed reply: ``{"breakdown": [...]}`` or the list itself."""
    if isinstance(obj, dict):
        obj = obj.get("breakdown")
    return read(obj)


# -- where an input's passage is written ------------------------------------------------------------------------------

def _strings(obj: Any) -> list[str]:
    """Every text and number in ``obj``, depth first: the words a commission field holds."""
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    if isinstance(obj, str):
        return [obj]
    if _number(obj):
        return [f"{obj:g}" if isinstance(obj, float) else str(obj)]
    return []


def text_finder(quest_root: Path, data: dict[str, Any], ids: set[str],
                labels: dict[str, str] | None = None) -> Callable[[str], tuple[str | None, str]]:
    """``find(from)`` -> ``(text, "")`` for the text an input names that FI holds (a commission field, or a source file
    copied into ``inputs/papers/``, named by its file name, its title or its label ``[n]``, as the plan's request shows
    it; ``labels``: source file -> label), else ``(None, why it is not checked)``. The commission's own ``breakdown`` is
    never a text a passage is found in (it would find itself)."""
    from . import commission as _commission
    from . import known_values as _known_values

    data = {k: v for k, v in data.items() if k != "breakdown"}
    papers = Path(quest_root) / "inputs" / "papers"
    names: dict[str, str] = {}
    staged_of = _commission.staged_names(data)
    for raw, staged in staged_of.items():
        for key in (raw, Path(raw).name, staged):
            names.setdefault(key.lower(), staged)
    for src in [kv.get("source") for kv in data.get("known_values") or [] if isinstance(kv, dict)] + list(
            data.get("sources") or []):
        src = src if isinstance(src, dict) else {}
        staged = staged_of.get(str(src.get("file") or ""))
        if staged and _text(src.get("title")):
            names.setdefault(_text(src["title"]).lower(), staged)
    for raw, label in (labels or {}).items():
        if raw in staged_of:
            for key in (str(label), f"[{label}]"):
                names.setdefault(key.lower(), staged_of[raw])
    if papers.is_dir():
        for p in papers.iterdir():
            if p.is_file():
                names.setdefault(p.name.lower(), p.name)

    def find(where: str) -> tuple[str | None, str]:
        said = where.strip().strip("`").strip()
        low = said.lower()
        if low == "commission" or low.startswith("commission."):
            obj: Any = data
            for key in [k for k in said.split(".")[1:] if k]:
                obj = obj.get(key) if isinstance(obj, dict) else None
            if obj is None:
                return None, f"the commission has no {said[len('commission.'):]!r}"
            return "\n".join(_strings(obj)), ""
        if said in ids:
            return None, "it is another part's output"
        staged = names.get(low) or names.get(" ".join(low.split())) or names.get(Path(said).name.lower())
        if staged is None:
            return None, f"FI holds no text of {said!r}" if said else "it does not say where it is written"
        text = _known_values._source_text(Path(quest_root), staged)
        return (text, "") if text.strip() else (None, f"FI could not read {staged!r}")

    return find


def check_passages(items: list[dict[str, Any]], find: Callable[[str], tuple[str | None, str]]) -> list[dict[str, Any]]:
    """``items`` with each input's passage looked for in the text its ``from`` names (``find``, :func:`text_finder`),
    by the quote check a commission's known value passes (``engine_base._quote_in_source``): ``passage_found`` true or
    false, or, when FI holds no such text or the passage is too short to look for, ``passage_unchecked`` with why."""
    from .commission import _too_short
    from .engine_base import _quote_in_source

    out = []
    for it in items:
        inputs = []
        for one in it.get("inputs") or []:
            one = {k: v for k, v in one.items() if k not in ("passage_found", "passage_unchecked")}
            if one.get("passage"):
                text, why = find(one.get("from") or "")
                if text is None:
                    one["passage_unchecked"] = why
                elif _too_short(one["passage"]):
                    one["passage_unchecked"] = "the passage is too short to look for"
                else:
                    one["passage_found"] = _quote_in_source(one["passage"], text)
            inputs.append(one)
        out.append({**it, "inputs": inputs})
    return out


def not_found(items: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """``(part id, input)`` for each input whose passage is not in the text it names."""
    return [(it["id"], one) for it in items for one in it.get("inputs") or [] if one.get("passage_found") is False]


# -- the record ---------------------------------------------------------------------------------------------------------

def commission_key(data: dict[str, Any]) -> str:
    """The commission a breakdown was made for: a hash of the commission as FI read it, so a breakdown kept in a quest
    folder is never used for another commission (one copied with the folder, or a commission changed since)."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def write(quest_root: Path, items: list[dict[str, Any]], source: str, notes: list[str] | None = None,
          error: str = "", key: str = "") -> dict[str, Any]:
    """Keep the breakdown in ``.fi/breakdown.json``; ``source`` is ``commission`` or ``model``; ``key`` is
    :func:`commission_key` of the commission it was made for. Returns the record."""
    from .frozen_protocol import now

    record: dict[str, Any] = {"source": source, "items": items, "notes": list(notes or []), "at": now(),
                              "commission_key": key, **({"error": error} if error else {})}
    fi = Path(quest_root) / ".fi"
    fi.mkdir(parents=True, exist_ok=True)
    (fi / FILE).write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return record


def load(quest_root: Path, key: str | None = None) -> dict[str, Any] | None:
    """The kept breakdown, or ``None`` when there is none, it cannot be read, or (``key`` given) it was made for another
    commission (:func:`commission_key`). A part that is not in the shape :func:`read` gives is left out, so what is shown
    never reads a field a part lacks."""
    try:
        record = json.loads((Path(quest_root) / ".fi" / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not isinstance(record.get("items"), list):
        return None
    if key is not None and record.get("commission_key") != key:
        return None
    # read again, so a part or a field not in the shape is left out or put right as when it was first read; the marks FI
    # set on each input after it (:func:`check_passages`) are kept
    items, _ = read(record["items"])
    marks = {(str(it.get("id")), one.get("what"), one.get("from"), one.get("passage")): one
             for it in record["items"] if isinstance(it, dict) and isinstance(it.get("inputs"), list)
             for one in it["inputs"] if isinstance(one, dict)}
    for it in items:
        for one in it["inputs"]:
            was = marks.get((it["id"], one["what"], one["from"], one["passage"])) or {}
            if isinstance(was.get("passage_found"), bool):
                one["passage_found"] = was["passage_found"]
            if isinstance(was.get("passage_unchecked"), str):
                one["passage_unchecked"] = was["passage_unchecked"]
    return {**record, "items": items}


# -- what the plan's model and plan.md are shown ----------------------------------------------------------------------

def _share(share: Any, hours: float | None) -> str:
    if share is None:
        return ""
    return f"{share:.0%} of the study's hours" + (f" (about {share * hours:.2g} h)" if hours else "")


def _drop(drop: Any) -> str:
    return "never dropped" if drop is None else f"dropped {_ordinal(drop)} when time is short"


def _ordinal(n: int) -> str:
    return {1: "first", 2: "second", 3: "third"}.get(n, f"{n}th")


def _part_line(it: dict[str, Any], hours: float | None) -> str:
    inputs = "; ".join(f"{one['what']} (from {one['from'] or 'not said'})" for one in it.get("inputs") or [])
    bits = [f"output: {it['output']}" if it.get("output") else "", f"inputs: {inputs}" if inputs else "",
            f"check: {it['check']}" if it.get("check") else "", _share(it.get("share"), hours),
            f"priority {it['priority']}" if it.get("priority") else "", _drop(it.get("drop"))]
    said = "; ".join(b for b in bits if b)
    return f"- {it['id']} [{it['kind']}] {it['does'].rstrip('.')}. {said[:1].upper()}{said[1:]}"


def plan_block(record: dict[str, Any] | None, hours: float | None = None) -> str:
    """The block the plan's model is shown: each part on one line, a search's objective and how it is shown to vary, a
    limit's comparisons, and what the plan must do with them. Empty when there are no parts."""
    items = (record or {}).get("items") or []
    if not items:
        return ""
    by = "the commission" if (record or {}).get("source") == "commission" else "FI, before this plan"
    lines = [f"\n\nHOW THE STUDY IS SPLIT (written by {by}; plan each part, give it the time its share says, and drop "
             "parts in the order given when the time is short)"]
    for it in items:
        lines.append(_part_line(it, hours))
        if it["kind"] == "search":
            lines.append(f"  objective: {it.get('objective') or '(not named)'}; shown to vary across designs before the "
                         f"search by: {it.get('varies_check') or '(not said)'}")
        for c in it.get("compares_with") or []:
            lines.append(f"  compared with {c['id']}: {c['expect'] or '(no expectation given)'}")
    fixed = [(it["id"], one) for it in items if it["kind"] == "reference" for one in it.get("inputs") or []
             if one.get("passage_found") is True]
    lines.append("What the plan does with this:")
    if any(it["kind"] == "reference" for it in items):
        lines.append("- Each number a reference part takes from its source is fixed in the plan exactly as the source "
                     "gives it, never fitted or tuned" + (", among them (FI found each passage in its source): " + "; ".join(
                         f"{pid}: {one['what']} (\"{one['passage']}\", {one['from']})" for pid, one in fixed)
                         if fixed else "."))
    missed = not_found(items)
    if missed:
        lines.append("- FI did not find these passages in the text they are said to come from, so their numbers are not "
                     "confirmed: " + "; ".join(f"{pid}: {one['what']} (from {one['from']})" for pid, one in missed))
    if any(it["kind"] == "search" for it in items):
        lines.append("- A search's objective is the raw quantity, never floored, capped or rounded, and the plan says how "
                     "it is shown to change across designs before the search starts.")
    return "\n".join(lines) + "\n"


def plan_lines(record: dict[str, Any] | None, hours: float | None = None) -> list[str]:
    """plan.md's section on how the study is split, and what FI could not confirm of it. Empty without a record."""
    if not record:
        return []
    items = record.get("items") or []
    by = "the commission" if record.get("source") == "commission" else "FI (one model call)"
    if not items:
        if not record.get("error") and not record.get("notes"):
            return []
        why = record.get("error") or "no part of it could be used"
        return [f"## {HEADING}", "", f"- The study was not split into parts before the plan: {why}.", ""]
    out = [f"## {HEADING}", "", f"Written by {by} before the plan; kept in `.fi/{FILE}`.", ""]
    for it in items:
        out.append(_part_line(it, hours).replace(f"- {it['id']} ", f"- **{it['id']}** ", 1))
        if it["kind"] == "search":
            out.append(f"  - Objective: {it.get('objective') or '(not named)'}; shown to vary before the search by: "
                       f"{it.get('varies_check') or '(not said)'}")
        for c in it.get("compares_with") or []:
            out.append(f"  - Compared with {c['id']}: {c['expect'] or '(no expectation given)'}")
    for pid, one in not_found(items):
        out.append(f"- The passage of {pid}'s input {one['what']!r} was not found in {one['from'] or 'its source'}, so "
                   f"it is not confirmed: \"{one['passage']}\"")
    out += [f"- {n[0].upper()}{n[1:]}." for n in record.get("notes") or []]
    return [*out, ""]
