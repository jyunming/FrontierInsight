"""The commission's ordered checks (and its exact known values) that the plan has no measurable check named for: the plan's
model is asked, for all of them together, which of its own checks is each one, or what its case and measure are; what FI
could not use of the answer is asked once more, with the reason.

FI matches a commission's check to the plan's checks by name (:func:`core.known_values.fill_checks`). A weaker model writes
the right check under a name of its own, and FI then adds a bare duplicate beside it: the order's check, with no case and no
measure, which the run cannot judge, so the paper would say "not run" of a check that did run. This module is the question
that closes that gap, and what FI believes of the answer:

* ``same_as``: the name of the plan's own check that is this very check. FI believes it only when that check exists, has a
  measure, serves this order alone, and its own expected value is the order's within the order's tolerance. The plan's check
  is then given the order's name (FI's fill writes the order's number, tolerance and reason on it, a check already harder
  than the order keeps its own numbers), so no duplicate is left; every criterion that named it names it by the new name.
* ``case`` and ``measure``: a check of the order in the terms of what the simulation returns. FI believes it only when
  the measure is a formula it can read that holds a name the simulation returns (not a
  constant: it has no name the simulation returns).
* ``cannot``: the reason the order cannot be judged. It stays in the plan without numbers and is set aside by the gate.

An answer FI does not believe leaves the order as it was: without a measure, so without numbers, set aside, and the paper
says it was not run. Nothing here guesses from the words of a check: the model decides what is the same check, FI checks
what can be checked from numbers.

Pure: the model is reached only through the ``ask`` callable.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Awaitable, Callable

from . import commission as _commission
from . import oracle_check as _oracle
from . import oracle_forms as _forms

FILE = "order_match.json"  # in the quest's `.fi/`: what was asked and answered, so a resumed quest does not ask again
_TEXT = 700  # the most characters of one check's words in the question


def _fold(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()


def _plain(name: Any) -> str:
    """A check's name as the answer wrote it, without the quotes or backticks it may have been put in."""
    return _fold(str(name).strip().strip("`'\""))


def _short(text: Any, n: int = _TEXT) -> str:
    text = " ".join(str(text if text is not None else "").split())
    return text if len(text) <= n else text[:n] + " ..."


def _measured(check: Any) -> bool:
    """Whether the plan's check says what number it reads (a ``measure``): the one thing FI cannot write for it."""
    return isinstance(check, dict) and bool(str(check.get("measure") or "").strip())


def wanted(protocol: Any, data: dict[str, Any]) -> list[dict[str, Any]]:
    """The commission's ordered checks and exact known values (a limit is a different kind of check and is not asked) that no
    check of ``protocol.oracles`` with a measure carries the name of, in the commission's order."""
    have = {_fold(o.get("name")): o for o in _oracle.declared(protocol if isinstance(protocol, dict) else None)}
    return [kv for kv in _commission.pinned(data)
            if not _commission.bound_of(kv) and not _measured(have.get(_fold(kv.get("name"))))]


def own_checks(protocol: Any, data: dict[str, Any]) -> list[dict[str, Any]]:
    """The plan's own checks a commission's check may be: those with a measure that are not named for a commission value."""
    named = {_fold(kv.get("name")) for kv in _commission.pinned(data)}
    return [o for o in _oracle.declared(protocol if isinstance(protocol, dict) else None)
            if _fold(o.get("name")) not in named and _measured(o)]


def _words(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str, sort_keys=True)


def own_lines(checks: list[dict[str, Any]]) -> str:
    """The plan's own checks as the question shows them: name, what it computes, case, measure, expected value, tolerance."""
    return "\n".join(
        f"- name `{o['name']}`; computes {_short(o.get('check') or o.get('reference') or o['measure'])}; "
        f"case {_short(_words(o.get('case')))}; measure {_short(o['measure'])}; expected {_short(o.get('expected'))}; "
        f"tolerance {_short(o.get('tolerance'))}" for o in checks) or "- (the plan has no check with a measure)"


def order_id(i: int) -> str:
    """The id an order is answered under (the names are long and hold punctuation; an id cannot be copied wrong)."""
    return f"C{i + 1}"


def order_lines(orders: list[dict[str, Any]]) -> str:
    """The commission's checks as the question shows them, each under its id: name, case in words, expected value,
    tolerance, why."""
    return "\n".join(
        f"- {order_id(i)} ({'ordered check' if kv.get('ordered') else 'known value'}) `{kv['name']}`; case {_short(kv.get('case'))}; "
        f"expected {kv['value']:g}; tolerance {kv['tolerance']:g}; why {_short(kv.get('passage'))}" for i, kv in enumerate(orders))


def settings_of(protocol: Any, own: list[dict[str, Any]]) -> dict[str, str]:
    """The settings the study knows: those its grid, its runs, its constants and numerical settings name, and those the cases
    of the plan's own checks name; each with the values the study runs it at, as the plan writes them, when it varies it
    between its runs (an order for several settings names them by these values)."""
    known: dict[str, str] = {}
    if isinstance(protocol, dict):
        for part in ("grid", "in_each_run", "constants", "numerical_settings"):
            value = protocol.get(part)
            if isinstance(value, dict):
                known.update({str(k): "" for k in value})
    for o in own:
        if isinstance(o.get("case"), dict):
            known.update({str(k): "" for k in o["case"] if str(k) not in known})
    varied = _oracle.study_settings(protocol)[1]
    return {k: json.dumps(varied[k], default=str, ensure_ascii=False) if k in varied else "" for k in sorted({*known, *varied})}


def _measure_problem(case: dict[str, Any], measure: Any) -> str:
    """Why ``measure`` cannot be the number of a check at ``case``, or ``""``."""
    if not isinstance(measure, str) or not measure.strip():
        return "it gives no measure"
    tree, why = _forms._tree(measure)
    if tree is None:
        return f"its measure cannot be read ({why})"
    names = _forms.names(measure)  # the names it takes from what the simulation returns (not its functions or constants)
    if not names:
        return "its measure holds no name the simulation returns, so it is a number FI would be told rather than measure"
    if (found := _forms.unreadable_measure({"case": case, "measure": measure})) is not None:
        return f"its measure cannot be read ({found})"
    # A measure that gives one number whatever the simulation returns (``max(20, 1)``, ``y - y``, ``0 * y``) is the number
    # itself written as a formula: it would pass whatever the code does. Computed at a few sets of returned values.
    gave: set[float] = set()
    for k in range(4):
        got = _forms.evaluate(measure, {n: 0.6 + 1.7 * (k + 1) * (i + 1) for i, n in enumerate(names)})
        if got.value is not None:
            gave.add(round(got.value, 9))
    if len(gave) < 2:
        return "its measure gives the same number whatever the simulation returns, so it measures nothing"
    return ""


def settle(protocol: dict[str, Any], orders: list[dict[str, Any]], answer: Any,
           own_list: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """``(protocol, record)``: ``protocol`` with each order's answer that FI believes written in, and ``record``, for each order,
    ``{"outcome": "matched" | "completed" | "cannot" | "refused", ...}`` with the plan's check it was matched to, or the
    reason. An order the answer does not name, or names in a form that cannot be read, is ``refused``. ``own_list``: the plan's
    checks an order may be (:func:`own_checks`: none is named for any value of the commission, asked or not)."""
    protocol = copy.deepcopy(protocol)
    given = answer.get("orders") if isinstance(answer, dict) else None
    given = given if isinstance(given, dict) else {}
    by_id = {_fold(k): v for k, v in given.items()}
    own = {_fold(o["name"]): o for o in own_list}
    record: dict[str, dict[str, Any]] = {}
    claims: dict[str, list[str]] = {}  # the plan's check -> the orders whose answer names it
    for i, kv in enumerate(orders):
        item = by_id.get(_fold(order_id(i)))
        if isinstance(item, dict) and isinstance(item.get("same_as"), str) and item["same_as"].strip():
            claims.setdefault(_plain(item["same_as"]), []).append(kv["name"])
    renames: dict[str, str] = {}  # the plan's check (folded) -> the name it takes
    added: list[dict[str, Any]] = []
    for i, kv in enumerate(orders):
        name = kv["name"]
        item = by_id.get(_fold(order_id(i)))
        if not isinstance(item, dict):
            record[name] = {"outcome": "refused", "why": "the answer has nothing for it"}
        elif isinstance(item.get("same_as"), str) and item["same_as"].strip():
            key = _plain(item["same_as"])
            check = own.get(key)
            expected = _oracle._num(check.get("expected")) if check else None
            if check is None:
                why = f"the plan has no check with a measure named {item['same_as'].strip()!r}"
            elif len(claims.get(key, [])) > 1:
                why = f"{check['name']!r} was given as the same check for more than one order"
            elif expected is None or abs(expected - float(kv["value"])) > float(kv["tolerance"]) * (1 + 1e-9):
                why = (f"the expected value of {check['name']!r} ({check.get('expected')!r}) is not the order's "
                       f"{kv['value']:g} within {kv['tolerance']:g}")
            else:
                renames[key] = name
                record[name] = {"outcome": "matched", "with": check["name"]}
                continue
            record[name] = {"outcome": "refused", "why": why, "answered": f"the same as {item['same_as'].strip()!r}"}
        elif isinstance(item.get("case"), dict) and item["case"] and "measure" in item:
            case = item["case"]
            if why := _measure_problem(case, item["measure"]):
                record[name] = {"outcome": "refused", "why": why, "answered": "a case and a measure"}
                continue
            measure = item["measure"].strip()
            added.append({"name": name, "check": measure, "case": case, "measure": measure})
            record[name] = {"outcome": "completed", "case": case, "measure": measure}
        elif isinstance(item.get("cannot"), str) and item["cannot"].strip():
            record[name] = {"outcome": "cannot", "why": _short(item["cannot"], 400)}
        else:
            record[name] = {"outcome": "refused", "why": "the answer is none of: the name of the plan's own check, a case and "
                                                         "a measure, or the reason it cannot be judged"}
    new_names = {_fold(a["name"]) for a in added} | {_fold(n) for n in renames.values()}
    renamed_to = {_fold(own[k]["name"]): v for k, v in renames.items()}
    oracles: list[Any] = []
    for o in protocol.get("oracles") if isinstance(protocol.get("oracles"), list) else []:
        key = _fold(o.get("name") if isinstance(o, dict) else o)
        if key in renamed_to:
            o = {**o, "name": renamed_to[key]}
        elif key in new_names:
            continue  # a check under the order's name with no measure: the one the answer replaces
        oracles.append(o)
    if oracles or added:
        protocol["oracles"] = oracles + added
    if renamed_to:
        for c in protocol.get("criteria") if isinstance(protocol.get("criteria"), list) else []:
            if isinstance(c, dict) and _fold(c.get("oracle")) in renamed_to:
                c["oracle"] = renamed_to[_fold(c["oracle"])]
    return protocol, record


def notes(record: dict[str, dict[str, Any]]) -> list[str]:
    """One plain sentence for each order whose answer was not believed or said it cannot be judged (plan.md says so)."""
    out = []
    for name, r in record.items():
        if r["outcome"] == "matched":
            out.append(f"The commission's check {name!r} is the plan's check {r['with']!r} (the plan's model said so, and its "
                       "expected value is the order's): FI named it for the commission, and wrote the order's number on it.")
        elif r["outcome"] == "completed":
            out.append(f"The plan had no check for the commission's check {name!r}: the plan's model gave it the case "
                       f"{json.dumps(r['case'], default=str)} and the measure `{r['measure']}`.")
        elif r["outcome"] == "cannot":
            out.append(f"The plan's model said the commission's check {name!r} cannot be judged ({r['why']}); it is set aside "
                       "and the paper says it was not run.")
        elif r["outcome"] == "refused":
            out.append(f"The plan's model's answer for the commission's check {name!r} was not used ({r['why']}); it has no "
                       "case or measure, so it is set aside and the paper says it was not run.")
    return out


def prompt(template: Any, protocol: dict[str, Any], orders: list[dict[str, Any]], own: list[dict[str, Any]],
           settings: dict[str, str], refused: dict[str, dict[str, Any]] | None = None) -> str:
    """``refused``: the record of the answer before, when these orders are asked again for what FI could not use of it."""
    again = "".join(f"- {order_id(i)}: {refused[kv['name']]['why']}\n" for i, kv in enumerate(orders)) if refused else ""
    return template.substitute(own=own_lines(own), orders=order_lines(orders), language=_forms.LANGUAGE,
                               settings="; ".join(f"{k} (the study runs {v})" if v else k for k, v in settings.items())
                               or "(none named)",
                               again_block=f"\nYou answered these before, and FI could not use the answer:\n{again}" if again else "")


async def match(protocol: dict[str, Any], data: dict[str, Any], ask: Callable[[str], Awaitable[Any]], template: Any,
                ) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    """``(protocol, record, answer text)``: one call of ``ask`` for every order in :func:`wanted`, its answer settled
    (:func:`settle`), and one more for the orders whose answer FI could not use. ``ask(prompt)`` returns the parsed answer
    (a mapping, or ``None`` when no reply could be read: every order is then ``refused``). Without an order to ask for there is
    no call and the record is empty."""
    orders = wanted(protocol, data)
    if not orders:
        return protocol, {}, ""
    own = own_checks(protocol, data)
    reply = await ask(prompt(template, protocol, orders, own, settings_of(protocol, own)))
    answer = reply if isinstance(reply, dict) else None
    out, record = settle(protocol, orders, answer, own)
    if answer is None:
        record = {n: {**r, "why": "no answer that could be read came back"} for n, r in record.items()}
    answers = [answer] if answer is not None else []
    if left := [kv for kv in orders if record[kv["name"]]["outcome"] == "refused"]:
        own = own_checks(out, data)
        reply = await ask(prompt(template, out, left, own, settings_of(out, own), record))
        if isinstance(reply, dict):
            out, second = settle(out, left, reply, own)
            record.update(second)
            answers.append(reply)
    return out, record, json.dumps(answers, default=str) if answers else ""
