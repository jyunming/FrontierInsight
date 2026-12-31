"""Whether a search for the best design needs one search for each value of a setting.

A plan has two places where a setting's values do not each get a search of their own. A setting in the block's
``in_each_run`` is gone through whole by every evaluation: one design is judged over all its values. A numerical condition
of the scan (in ``grid`` and in ``fixed``) is measured at the starting design only, and the search holds it at one value. A
study that wants the best design at each value of such a setting (the worst case at each problem size, say) would get one
design for all sizes, or the starting design's values, reported as the best at each. Neither the block nor the results'
wording shows it, so the plan's model is asked about each such setting (:func:`prompt`), and one it wants searched at each
value is named under ``search_at_each``, which FI's search goes by (:func:`core.optimise_search.compared_axes`).
"""

from __future__ import annotations

import copy
import json
import string
from typing import Any

from .optimisation_plan import middle
from .optimise_search import compared_axes

FILE = "search_values.json"
NOTE = "the search is made at each value of a setting"  # of the plan version FI wrote
EACH, TOGETHER, ONE = "each", "together", "one"


def _block(design: Any) -> dict[str, Any]:
    protocol = design.get("protocol") if isinstance(design, dict) else None
    block = protocol.get("optimisation") if isinstance(protocol, dict) else None
    return block if isinstance(block, dict) else {}


def inside(design: Any) -> dict[str, list[Any]]:
    """The settings every evaluation of the design's search goes through whole, ``{}`` for a design with no search."""
    found = _block(design).get("in_each_run")
    return {str(k): v for k, v in found.items() if isinstance(v, list) and len(v) > 1} if isinstance(found, dict) else {}


def _numbers(values: Any) -> bool:
    return isinstance(values, list) and bool(values) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)


def scanned(design: Any) -> dict[str, list[Any]]:
    """The numerical conditions the scan measures at the starting design only: the search holds each at one value."""
    block = _block(design)
    grid, fixed = block.get("grid"), block.get("fixed")
    if not isinstance(grid, dict) or not isinstance(fixed, dict):
        return {}
    variables = {str(v.get("name")) for v in block.get("design_variables") or [] if isinstance(v, dict)}
    searched = compared_axes(block)
    return {str(k): v for k, v in grid.items()
            if _numbers(v) and len(set(v)) > 1 and str(k) in fixed and str(k) not in searched and str(k) not in variables}


def settings(design: Any) -> dict[str, list[Any]]:
    """Every setting whose values do not each get a search of their own and could: FI compares searches at values that are all
    numbers or all names, so one whose values are something else (pairs, say) keeps the one design for all of them."""
    return {k: v for k, v in {**scanned(design), **inside(design)}.items() if k in compared_axes(_block(moved(design, [k])))}


def _short(values: list[Any]) -> str:
    shown = [str(v) for v in (values if len(values) <= 12 else [*values[:8], "...", values[-1]])]
    return ", ".join(shown) + (f" ({len(values)} values)" if len(values) > 12 else "")


def prompt(template: string.Template, design: dict[str, Any], topic: str, commission: Any = None) -> str:
    """The question about :func:`settings`, with what the study asks (``topic`` and the commission's own success conditions)."""
    block, protocol = _block(design), design.get("protocol") or {}
    objective = block.get("objective") if isinstance(block.get("objective"), dict) else {}
    searched = [str(a) for a in compared_axes(block)]
    asked = [str(topic).strip()]
    for c in (commission.get("success") or []) if isinstance(commission, dict) else []:
        if isinstance(c, dict):
            asked.append("- " + "; ".join(" ".join(str(c[k]).split()) for k in ("condition", "verify") if c.get(k)))
    results = [f"- `{m['id']}`: {' '.join(str(m.get('estimand') or m.get('label') or '').split())}"
               for m in protocol.get("metrics") or [] if isinstance(m, dict) and m.get("id")]
    names, whole = settings(design), inside(design)
    return template.substitute(
        names=", ".join(f"`{n}`" for n in names),
        entries=json.dumps({n: {"needs": f"<{EACH} | {TOGETHER} | {ONE}>", "why": "<one sentence>"} for n in names},
                           indent=1, ensure_ascii=False),
        scan=("each combination of " + ", ".join(f"`{g}`" for g in searched)) if searched else "the whole study",
        variables=", ".join(f"`{v.get('name')}`" for v in block.get("design_variables") or [] if isinstance(v, dict)),
        objective=objective.get("quantity"), meaning=" ".join(str(objective.get("meaning") or "").split()).rstrip("."),
        direction="high" if objective.get("direction") == "maximise" else "low",
        settings="\n".join([
            *(f"- `{k}`: {_short(v)}. Every evaluation tries one design and goes through all these values with it, so the search "
              f"finds one design for all of them." for k, v in names.items() if k in whole),
            *(f"- `{k}`: {_short(v)}. The search is made at {(block.get('fixed') or {}).get(k)} only; at the other values FI "
              f"only measures the starting design." for k, v in names.items() if k not in whole)]),
        question="\n".join(asked), results="\n".join(results) or "(none named)",
        method=str(design.get("method") or "").strip())


def read(answer: Any, asked: dict[str, list[Any]]) -> dict[str, dict[str, str]]:
    """``{setting: {"needs", "why"}}`` of the settings the answer decides."""
    out = {}
    for name in asked:
        row = answer.get(name) if isinstance(answer, dict) else None
        if isinstance(row, dict) and row.get("needs") in (EACH, TOGETHER, ONE):
            out[name] = {"needs": row["needs"], "why": " ".join(str(row.get("why") or "").split())[:400]}
    return out


def moved(design: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """``design`` with a search at each value of the settings ``names`` (``search_at_each``). One that every evaluation went
    through is taken out of ``in_each_run`` and scanned, held in ``fixed`` at the value FI holds a compared
    setting at. Its ``method`` says so too: the code is written from it."""
    out = copy.deepcopy(design)
    block = out["protocol"]["optimisation"]
    whole = block.get("in_each_run") if isinstance(block.get("in_each_run"), dict) else {}
    for name in names:
        if name not in whole:
            continue  # the scan has it already
        values = whole.pop(name)
        block["grid"] = {**(block.get("grid") or {}), name: values}
        block["fixed"] = {**(block.get("fixed") or {}),
                          name: middle(values) if _numbers(values) else values[0]}
        for part in block.get("sub_studies") or []:  # each part of the scan compares it too
            if isinstance(part, dict) and isinstance(part.get("vary"), list) and name not in part["vary"]:
                part["vary"].append(name)
    if not whole:
        block.pop("in_each_run", None)
    block["search_at_each"] = list(dict.fromkeys([*(block.get("search_at_each") or []), *names]))
    listed = ", ".join(f"`{n}`" for n in names)
    out["method"] = (f"{str(out.get('method') or '').rstrip()} FI searches for the best design at each value of {listed} on its "
                     f"own: one evaluation is one design at one value of {'it' if len(names) == 1 else 'each'}.").strip()
    return out


def said(answers: dict[str, dict[str, str]], names: list[str]) -> str:
    """The plan's note on what was moved."""
    return "; ".join(f"FI searches for the best design at each value of `{n}` on its own, not for one design for all of them"
                     + (f" ({answers[n]['why'].rstrip('.')})" if answers[n]["why"] else "") for n in names) + "."


def _about(design: Any) -> dict[str, list[Any]]:
    """What an answer about each setting rests on, besides the study's question: its values and what the search is for."""
    objective = _block(design).get("objective")
    aim = [objective.get("quantity"), objective.get("direction")] if isinstance(objective, dict) else []
    return {name: [values, *aim] for name, values in settings(design).items()}


def kept(text: str, design: Any) -> dict[str, dict[str, str]]:
    """The answers of an earlier plan of the study (:func:`dump`) that hold for ``design``: a plan written again is not asked
    about again, unless a setting has other values now or the search is for something else."""
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    about = _about(design)
    return read(data, {n: a for n, a in about.items() if isinstance(data.get(n), dict) and data[n].get("about") == a}) \
        if isinstance(data, dict) else {}


def dump(answers: dict[str, dict[str, str]], design: Any) -> str:
    about = _about(design)
    return json.dumps({n: {**a, "about": about[n]} for n, a in answers.items()}, indent=1, ensure_ascii=False) + "\n"
