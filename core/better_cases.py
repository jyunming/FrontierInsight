"""Whether a search for the best design can find a better design where a source says there is one.

A search that ends with nothing better than the baseline says little unless the same search is shown to find a better
design where one is known. So the plan's model is asked once which designs the sources report as better than the baseline,
at which setting, written in the search's own design variables (:func:`prompt`; the answer is kept in ``.fi/`` :data:`FILE`,
so a resume or a redesign does not ask again). FI trusts no such design: it computes each one beside the baseline there
(:class:`Test`), and searches only where one really is better, at one setting:

* at a setting the study does not search, by a search of its own on a copy of the block (the same variables, method and
  budget; the source's design is neither given to it nor one of its starts), inside :data:`SHARE` of the search's time;
* at a setting the study searches anyway, by the study's own search, which then takes that setting first (``search_first``,
  :func:`in_plan`).

What it finds is judged on new evaluations of the source's design, the baseline and the search's best designs (the ones FI's
check of a study's own search recomputes, :func:`core.optimum_check.candidates`: the first alone may be a lucky number), kept in
``.fi/`` :data:`RECORD` alone: no table, figure or best design of the study holds it. The paper gets one plain sentence
(:func:`said`). Nothing here stops a study: what could not be asked, computed or searched is that sentence.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
import string
import time
from pathlib import Path
from typing import Any

from . import optimisation_plan as _plan
from . import optimise as _optimise
from . import optimise_search as _search
from . import optimum_check as _check
from . import search_workers as _workers
from . import trial_runner as _trials
from .commission import number_in_text
from .execution import SettingsGate
from .plan_ledger import quote_found
from .run_estimate import plain_duration

FILE = "better_cases.json"
RECORD = "better_case_test.json"
JOURNAL = "better_case_test.jsonl"
NOTE = "the search's order and ranges hold a design a source reports as better"  # of the plan version FI wrote
#: The share of the search's time the test may take, the computing of the named designs included.
SHARE = 0.2
#: "Better": by more than this many standard errors of the difference.
ERRORS = 3.0
#: The runs a design is judged on when its simulation draws random numbers and gives no error of its own: fewer do not show how
#: much a run differs from the next.
RUNS = 5
#: The time kept for the test's search, in times of what FI's evaluations before it say it takes.
SPARE = 2.0
#: The search's best is as good as the source's design when it is behind by less than this share of what that design gains.
NEAR = 0.01
_SEEDS = "better case"  # the family of seeds the designs are judged on: none of them the search's
_SHOWN = ("objective", "design_variables", "fixed", "constraints", "baseline", "grid", "in_each_run")


# ---- the question ------------------------------------------------------------------------------------------------


def source_name(meta: dict[str, Any]) -> str:
    """A source as a sentence names it: its authors and year, else its title. Never by number: the paper numbers it anew."""
    authors = meta.get("authors") or []
    names = [(a.split(",")[0] if "," in a else a.split()[-1]) for a in map(str, authors if isinstance(authors, list) else [authors])
             if a.strip()]
    who = " and ".join(names) if len(names) < 3 else f"{names[0]} et al."
    year = str(meta.get("year") or meta.get("published") or "")[:4]
    title = " ".join(str(meta.get("title") or "").split())
    return who + (f" ({year})" if year else "") if who else f'"{title}"' if title else "a source"


def prompt(template: string.Template, design: dict[str, Any], block: dict[str, Any], topic: str,
           sources: list[dict[str, str]]) -> str:
    objective = block["objective"]
    return template.substitute(
        quantity=objective["quantity"], meaning=" ".join(str(objective.get("meaning") or "").split()).rstrip("."),
        direction="large" if objective.get("direction") == "maximise" else "small", topic=str(topic).strip(),
        method=str(design.get("method") or "").strip(),
        block=json.dumps({k: block[k] for k in _SHOWN if block.get(k)}, ensure_ascii=False, indent=1, default=str),
        sources="\n\n".join(f"[{s['label']}] {s['text']}" for s in sources))


def about(block: dict[str, Any]) -> str:
    """What the answer rests on: the goal, the design variables (not their ranges, which FI may widen) and the baseline."""
    parts = [block["objective"].get("quantity"), block["objective"].get("direction"), block["baseline"].get("values"),
             [[v.get("name"), v.get("kind"), v.get("shape"), v.get("values")] for v in block["design_variables"]]]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def read(answer: Any, sources: list[dict[str, str]]) -> dict[str, Any]:
    """The entries of the answer whose quote is in a source, each with the name of the source that holds it."""
    if not isinstance(answer, dict) or not isinstance(answer.get("known_designs"), list):
        raise ValueError("the answer names no list `known_designs`")

    def held(entry: Any) -> str:
        labelled = sorted(sources, key=lambda s: f"[{s['label']}]" not in str(entry.get("source")))
        return next((s["name"] for s in labelled if quote_found(entry.get("quote"), s["text"])), "")

    def kept(key: str, *fields: str) -> list[dict[str, Any]]:
        rows = [e for e in answer.get(key) or [] if isinstance(e, dict)]
        return [{**{f: e.get(f) for f in fields}, "quote": e.get("quote"), "source": who} for e in rows if (who := held(e))]

    return {"known_designs": [c for c in kept("known_designs", "values", "at", "chosen")
                              if isinstance(c["values"], dict)][:3],
            "left_out": kept("left_out", "case", "why")}


def load(fi_dir: Path) -> dict[str, Any]:
    return _json(fi_dir / FILE)


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# ---- one named design against the block --------------------------------------------------------------------------


def _at(at: Any, block: dict[str, Any]) -> dict[str, Any]:
    """The settings of the study a named design is given at that differ from the ones the search holds. ``ValueError``: one
    the simulation could not be given (a setting it does not have, a name none of the study's, a number for a name)."""
    fixed, inside, grid = block.get("fixed") or {}, _search.in_each_run(block), block.get("grid") or {}
    variables, numerical = {str(v["name"]) for v in block["design_variables"]}, _search.search_settings(block)
    out = {}
    for name, value in (at if isinstance(at, dict) else {}).items():
        if name in variables or name in numerical:
            continue  # the design's own values and FI's own numerical settings stand
        has = [*inside.get(name, []), *(grid.get(name) or []), *([fixed[name]] if name in fixed else [])]
        if not has:
            raise ValueError(f"`{name}` is not a setting of the study")
        if not any(_search._same(value, v) for v in has) and not (
                _search._number(value) and all(_search._number(v) for v in has)):
            raise ValueError(f"the study has no {name} = {value}")
        if isinstance(value, float) and value.is_integer() and all(isinstance(v, int) for v in has):
            value = int(value)  # a size written 2e4 is given to the simulation as the whole number it is
        if name in inside or not _search._same(value, fixed.get(name)):
            out[str(name)] = value
    return out


def _wide(block: dict[str, Any], values: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """``(the design variables with each range just wide enough for the design ``values``, {variable: its new lowest and
    highest value})``. ``ValueError`` when the search could still not hold it (another variable, a value held or a choice)."""
    names = [str(v["name"]) for v in block["design_variables"]]
    if set(values) != set(names):
        raise ValueError("it does not give every design variable of the search, and only those")
    out, moved = [], {}
    for variable in copy.deepcopy(block["design_variables"]):
        name, shape = str(variable["name"]), _search._shape(variable)
        flat = _search._flatten_to(shape or (), values[name]) if shape is not None else [values[name]]
        if _search._kind(variable) != "choice":
            index = _plan.indices(list(shape)) if shape is not None else [()]
            low = [_plan.bound_at(variable["low"], i) for i in index]
            high = [_plan.bound_at(variable["high"], i) for i in index]
            if any(not _search._number(x) or (lo == hi and x != lo) for x, lo, hi in zip(flat, low, high)):
                raise ValueError(f"`{name}` holds a value the search cannot change")
            if any(x < lo or x > hi for x, lo, hi in zip(flat, low, high)):
                low, high = [min(p) for p in zip(low, flat)], [max(p) for p in zip(high, flat)]
                moved[name] = [min(low), max(high)]
                variable["low"] = _search._nest(shape, low) if shape is not None else low[0]
                variable["high"] = _search._nest(shape, high) if shape is not None else high[0]
        out.append(variable)
    if not _search.Space(out).inside(values):
        raise ValueError("a value is not one its design variable takes")
    return out, moved


def case_of(entry: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """A named design as FI computes it: the block it is computed on (``block``), the design, the setting, the ranges
    widened for it, and ``level`` when the study's own search is made there. ``ValueError``: it cannot be computed, or it is
    the baseline."""
    at = _at(entry.get("at"), block)
    variables, moved = _wide(block, entry["values"])
    space = _search.Space(variables)
    design = space.canonical(entry["values"])
    if space.key(design) == space.key(space.canonical(block["baseline"]["values"])):
        raise ValueError("baseline")
    here = {k: v for k, v in block.items() if k not in ("grid", "sub_studies", "search_at_each", "search_first",
                                                        "known_designs", "target")}
    inside = _search.in_each_run(block)
    here.update(design_variables=variables, search_method=_plan.effective_method(block)[0],
                fixed={**(block.get("fixed") or {}), **{k: v for k, v in at.items() if k not in inside}})
    if inside:
        here["in_each_run"] = {k: [at[k]] if k in at else v for k, v in inside.items()}
    level: dict[str, Any] | None = None
    if not set(at) & set(inside):
        axes = _search.compared_axes(block)
        wanted = {a: here["fixed"].get(a) for a in axes}
        if not axes:
            level = {} if not at else None
        elif set(at) <= set(axes) and _search._most_alternatives(block, axes) <= _search.MAX_LISTED_ALTERNATIVES:
            level = next((lv for lv in _search.compared_levels(block)
                          if all(_search._same(lv[a], wanted[a]) for a in axes)), None)
    return {"block": here, "design": design, "at": {**{a: here["fixed"].get(a) for a in _search.compared_axes(block)}, **at},
            "widened": moved, "level": level, "source": entry["source"], "chosen": bool(entry.get("chosen"))}


def in_plan(block: dict[str, Any], named: list[dict[str, Any]], words: str) -> dict[str, Any]:
    """What the plan's search needs for the first named design that is at a setting it searches anyway: that setting first
    (``search_first``), and each range just wide enough for the design (``design_variables``), except one with an end the
    person's own words (``words``) give. ``{}`` when it needs nothing."""
    for entry in named:
        try:
            case = case_of(entry, block)
        except ValueError:
            continue
        if case["level"] is None:
            continue
        out: dict[str, Any] = {}
        if case["level"] and not all(_search._same(v, _search.compared_levels(block)[0][k]) for k, v in case["level"].items()):
            out["search_first"] = case["level"]
        theirs = {str(v["name"]) for v in block["design_variables"] if any(
            _search._number(x) and number_in_text(x, words)
            for end in ("low", "high") for x in _search._leaves([v.get(end)]))}
        if wide := set(case["widened"]) - theirs:
            out["design_variables"] = [n if str(n["name"]) in wide else v
                                       for n, v in zip(case["block"]["design_variables"], block["design_variables"])]
            out["said"] = ("FI widened the range of " + ", ".join(
                f"`{n}` to {case['widened'][n][0]:g} to {case['widened'][n][1]:g}" for n in case["widened"] if n in wide)
                + f", so that the search can reach a design {case['source']} reports as better.")
        return {k: v for k, v in out.items() if block.get(k) != v}
    return {}


# ---- the test ----------------------------------------------------------------------------------------------------


class Test:
    """The named designs, computed and searched for beside the study's own search: :meth:`before` it, :meth:`after` it."""

    __test__ = False  # not a class of tests

    def __init__(self, executor: Any, python: Any, quest_root: Path, module: str, protocol: dict[str, Any], *,
                 base_seed: int, env: dict[str, str] | None, log: Any, at_once: int) -> None:
        self.executor, self.python, self.root, self.module, self.log = executor, python, quest_root, module, log
        self.fi, self.seed, self.at_once, self.active = quest_root / ".fi", int(base_seed), max(1, at_once), False
        try:
            self._set_up(protocol, env)
        except Exception as e:  # noqa: BLE001 -- the study runs without the test
            self.active = False
            if log is not None:
                log.warning("[optimise] the test of the search could not be set up: %s: %s", type(e).__name__, e)

    def _set_up(self, protocol: dict[str, Any], env: dict[str, str] | None) -> None:
        quest_root, module, log = self.root, self.module, self.log
        self.block = _plan.normalize(_optimise.block_of(protocol))[0] or {}
        self.entry = _trials.study_entry(_trials.entries(quest_root / module))
        answer = load(self.fi)
        self.named = answer.get("known_designs") or []
        self.active = bool(self.named and self.entry and self.block.get("evaluation_budget")
                           and answer.get("about") == about(self.block))
        if not self.active:
            for name in (RECORD, JOURNAL):
                (self.fi / name).unlink(missing_ok=True)
            return
        thresholds = protocol.get("thresholds") if isinstance(protocol.get("thresholds"), dict) else None
        self.key = _optimise._run_key(quest_root, quest_root / module, {**self.block, "named": self.named}, self.seed,
                                      self.entry, thresholds)
        self.runs = int(self.block.get("runs_per_evaluation") or 1) if self.entry == "run_trial" else 1
        # one run of a simulation that draws random numbers says nothing of chance unless it gives its own error
        self.chance = self.entry == "run_trial" and not _search.objective_exact(protocol)
        self.how = {"base_seed": self.seed, "env": env, "thresholds": thresholds, "log": log,
                    "gate": SettingsGate(self.at_once, log=log), "errors": _search.error_names(protocol)}
        self.state = _json(self.fi / RECORD)
        self.answers: dict[str, Any] = {}
        self.workers: Any = None  # the processes that stay open for its search (core/search_workers.py)
        self.share_key = _workers.key_of(self.block, quest_root / module, thresholds)
        if self.state.get("key") != self.key:
            self.state = {"key": self.key}
            (self.fi / RECORD).unlink(missing_ok=True)
        try:
            head, *rows = [json.loads(x) for x in (self.fi / JOURNAL).read_text(encoding="utf-8").splitlines()]
            if head == {"key": self.key}:
                self.answers = {r["id"]: r["reply"] for r in rows}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if not self.answers:
            (self.fi / JOURNAL).write_text(json.dumps({"key": self.key}) + "\n", encoding="utf-8")

    def _save(self, **more: Any) -> None:
        self.state.update(more)
        (self.fi / RECORD).write_text(json.dumps(self.state, indent=1, default=str) + "\n", encoding="utf-8")

    async def _sharing(self, budget_s: float) -> dict[str, Any]:
        """What FI found about evaluating the study's designs one after another in processes that stay open (asked now when it
        was not yet, for the study's search as well): starting a process often takes most of an evaluation."""
        if not _workers.can_share(self.executor, _plan.evaluations(self.block)[0]):
            return {}
        known = _workers.found(self.root, self.share_key) or await _workers.measure(
            self.executor, self.python, self.root, self.module, self.entry, _optimise.workers_sample(self.block),
            key=self.share_key, objective=self.block["objective"]["quantity"], at_once=1, runs=self.runs, base_seed=self.seed,
            env=self.how["env"], thresholds=self.how["thresholds"], in_each_run=_search.in_each_run(self.block) or None,
            errors=self.how["errors"], budget_s=budget_s, log=self.log)
        return known if known.get("ok") else {}

    def _open(self, block: dict[str, Any], sharing: dict[str, Any], limit_s: float) -> None:
        self.workers = _workers.SearchWorkers(
            self.executor, self.python, self.root, self.module, self.entry, at_once=self.at_once, runs=self.runs,
            base_seed=self.seed, env=self.how["env"], thresholds=self.how["thresholds"], gate=self.how["gate"],
            in_each_run=_search.in_each_run(block) or None, errors=self.how["errors"], unsteady=sharing.get("unsteady") or (),
            limit_s=limit_s + 600.0, log=self.log) if sharing else None

    async def _close(self, check_s: float = 0.0) -> str:
        """End those processes; why their results may not be used (``""``: they may)."""
        workers, self.workers = self.workers, None
        if workers is not None:
            await workers.close(check_s=check_s)
        return workers.wrong if workers is not None else ""

    async def _ask(self, block: dict[str, Any], designs: list[dict[str, Any]], until: float, *,
                   fresh: bool = False, runs: int = 0) -> list[dict[str, Any]]:
        """The answers for ``designs`` on ``block``, up to ``at_once`` at the same time; one already answered (a resume) is
        not computed again. ``fresh``: on seeds the search never used. ``runs``: of each design, instead of the search's."""
        cells = [_search.cell_of(block, d) for d in designs]
        ids = [hashlib.sha256(json.dumps([c, fresh, *([runs] if runs else [])], sort_keys=True, default=str).encode()).hexdigest()[:24]
               for c in cells]
        todo = {i: c for i, c in zip(ids, cells) if i not in self.answers}
        order, now = list(todo), {}

        def done(k: int, answer: dict[str, Any], loaded: str) -> None:
            now[order[k]] = answer
            if ("values" in answer or "failed" in answer) and not loaded and not answer.get("process"):
                self.answers[order[k]] = answer
                _optimise._journal_row(self.fi / JOURNAL, {"id": order[k], "reply": answer})

        if todo:
            await _optimise.evaluate_many(
                self.executor, self.python, self.root, self.module, self.entry, list(todo.values()), at_once=self.at_once,
                runs=runs or self.runs, deadline=until, seed_key=_SEEDS if fresh else "", on_done=done,
                workers=None if runs else self.workers,  # (they make the search's own number of runs)
                in_each_run=_search.in_each_run(block) or None, **self.how)
        return [self.answers.get(i) or now.get(i) or {"failed": "no answer"} for i in ids]

    async def _values(self, block: dict[str, Any], designs: dict[str, dict[str, Any]], until: float, *,
                      fresh: bool = False) -> dict[str, dict[str, Any]]:
        """Each design's objective with its standard error (the code's own, else the spread of at least :data:`RUNS` runs, when
        it draws random numbers); ``ok``: it was computed and meets every limit of the study."""
        out, name, asked = {}, block["objective"]["quantity"], list(designs.values())
        more = max(self.runs, int(self.block.get("check_runs") or 1)) if fresh and self.entry == "run_trial" else self.runs
        replies = await self._ask(block, asked, until, fresh=fresh, runs=more if more != self.runs else 0)
        one = [float(reply.get("elapsed_s") or 0.0) for reply in replies]
        if self.chance and more < RUNS and any("values" in reply and not any(
                _search._number(reply["values"].get(e)) for e in self.how["errors"]) for reply in replies):
            replies = await self._ask(block, asked, until, fresh=fresh, runs=RUNS)
        for who, reply, seconds in zip(designs, replies, one):
            judged = _search.judge(block, reply.get("values"), str(reply.get("failed") or reply.get("stop") or ""))
            error = next((v for e in self.how["errors"] if _search._number(v := (reply.get("values") or {}).get(e))), None)
            runs = [t.get(name) for t in reply.get("trials") or []]
            if error is None and len(runs) > 1 and all(_search._number(x) for x in runs):
                error = statistics.stdev(runs) / math.sqrt(len(runs))
            out[who] = {"value": judged["objective"], "error": error, "computed": judged["status"] == "ok",
                        "ok": judged["status"] == "ok" and judged["feasible"], "seconds": seconds,
                        "judged_s": max(seconds, float(reply.get("elapsed_s") or 0.0)),
                        **({"why": judged["reason"]} if judged["reason"] else {})}
        return out

    def _beats(self, a: dict[str, Any], b: dict[str, Any], *, counts: bool = True) -> bool:
        """``a`` meets every limit of the study and is better than ``b`` by more than the error of the two, and (``counts``) by
        what the study's plan counts as better."""
        if not a["ok"] or not b["ok"]:
            return bool(a["ok"] and b["computed"])
        room = max(ERRORS * math.hypot(a["error"] or 0.0, b["error"] or 0.0), 1e-9 * (1.0 + abs(b["value"])),
                   (_check._threshold(self.block, b["value"])[0] or 0.0) if counts else 0.0)
        return _search._sign(self.block) * (b["value"] - a["value"]) > room

    async def before(self, limit_s: float) -> int:
        """Compute each named design beside the baseline, before the study's search. Returns the seconds of the search's
        ``limit_s`` this test takes in all: what it used, and what it keeps for its own search. The same after a resume."""
        if not self.active or "held_s" in self.state:
            return int(self.state.get("held_s") or 0) if self.active else 0
        began = time.monotonic()
        try:
            self._save(**await self._chosen(began, SHARE * float(limit_s)))
        except Exception as e:  # noqa: BLE001 -- the study's search does not wait for its test
            self._save(outcome="not_tested", why="the test could not run", keep_s=0.0)
            if self.log is not None:
                self.log.warning("[optimise] the designs the sources report as better could not be tried: %s: %s", type(e).__name__, e)
        self._save(held_s=math.ceil(time.monotonic() - began + self.state["keep_s"]))
        return int(self.state["held_s"])

    async def _chosen(self, began: float, room: float) -> dict[str, Any]:
        """The first named design that is better than the baseline here, one at a setting the study searches before any
        other, and whether and how a search can be tried there within ``room`` seconds."""
        cases, unusable = [], []
        for number, entry in enumerate(self.named):
            try:
                case = case_of(entry, self.block)
            except (ValueError, KeyError, TypeError) as e:
                unusable.append({"source": entry["source"], "why": str(e)})
                continue
            values = await self._values(case["block"], {"named": case["design"], "baseline": case["block"]["baseline"]["values"]},
                                        began + room / 2)
            cases.append({"number": number, **{k: case[k] for k in ("source", "at", "design", "chosen", "widened", "level")},
                          "values": values})
        out: dict[str, Any] = {"unusable": unusable, "computed": cases, "keep_s": 0.0}
        better = sorted((c for c in cases if self._beats(c["values"]["named"], c["values"]["baseline"])),
                        key=lambda c: c["level"] is None)
        if not better:
            counted = [c for c in cases if c["values"]["named"]["computed"] and c["values"]["baseline"]["computed"]]
            late = any(v.get("why") == "time" for c in cases for v in c["values"].values())
            return {**out, **(counted[0] if counted else {k: cases[0][k] for k in ("source", "at", "chosen")} if cases else {}),
                    "outcome": "not_better" if counted else "not_computed", "late": late}
        out.update(better[0])
        if better[0]["level"] is not None:
            again = self._again(better[0]["values"])
            if again > began + room - time.monotonic():
                return {**out, "outcome": "not_tested", "why": "computing the designs there again did not fit the time allowed for the test"}
            return {**out, "keep_s": again}
        try:
            block, needs = await self._fitting(case_of(self.named[better[0]["number"]], self.block), better[0]["values"], began + room)
        finally:
            await self._close()
        if block is None:
            each = max(v["seconds"] for v in better[0]["values"].values())
            return {**out, "outcome": "not_tested", "why": f"one evaluation there takes about {plain_duration(each)}, so a search "
                                                           "of the study's size did not fit the time allowed for the test"}
        return {**out, "block": block, "keep_s": max(0.0, min(needs, began + room - time.monotonic()))}

    def _again(self, values: dict[str, dict[str, Any]]) -> float:
        """The seconds the designs it is judged on take on new evaluations."""
        n = 2 + _plan.CHECK_CANDIDATES
        return math.ceil(n / min(n, self.at_once)) * max(v["judged_s"] for v in values.values())

    async def _fitting(self, case: dict[str, Any], values: dict[str, dict[str, Any]], until: float) -> tuple[dict[str, Any] | None, float]:
        """``(the block to search on, the seconds to keep for it)``. The block is at the study's own numerical settings when a
        search of the study's size fits before ``until``, else at the first coarser ones at which it does and the source's design
        is still better than the baseline by more than the error there; ``None`` when there are none."""
        from .run_checks import _one_step_coarser

        block, budget, kept = case["block"], self.block["evaluation_budget"], self._again(values)
        beside = max(1, min(self.at_once, int(budget["starts"])))
        sharing = await self._sharing((until - time.monotonic()) / 4)
        self._open(block, sharing, until - time.monotonic())
        starting = max(0.0, float(sharing.get("own_process_s") or 0.0) - float(sharing.get("alone_s") or 0.0))
        while True:
            each = max(max(v["seconds"] for v in values.values()) - starting, float(sharing.get("alone_s") or 0.0))
            left = until - time.monotonic() - kept - float(sharing.get("start_s") or 0.0)
            takes = int(budget["starts"]) * int(budget["per_start"]) * each / beside
            if takes <= left:
                return block, SPARE * takes + kept + 2.0 * float(sharing.get("start_s") or 0.0) + 5.0
            coarser = _one_step_coarser(block)
            if not coarser or left <= 0:
                return None, 0.0
            block = {**block, "numerical_settings": {
                k: {**(s if isinstance(s, dict) else {}), "search": coarser.get(k, _search.search_settings(block)[k])}
                for k, s in block["numerical_settings"].items()}}
            values = await self._values(block, {"named": case["design"], "baseline": block["baseline"]["values"]},
                                        time.monotonic() + left / 2)
            starting = 0.0 if self.workers is not None and not self.workers.stopped else starting
            if not self._beats(values["named"], values["baseline"]):
                return None, 0.0

    async def _search(self, until: float) -> dict[str, Any]:
        """A search as the study's own (:func:`core.optimise_search.search`), never told of the source's design."""
        block = self.state["block"]
        gen = _search.search(block, seed=self.seed, batch=self.at_once > 1, stop_flat=False, stop_stepped=False,
                             keep=self.how["errors"])
        try:
            request = next(gen)
            while True:
                if request["kind"] == "drive":
                    left = until - time.monotonic()
                    reply: Any = {"stop": "time"} if left <= 0 else await _optimise._drive(
                        self.executor, self.python, self.root, request["spec"], timeout_s=left, env=self.how["env"])
                elif request["kind"] == "evaluate_many":
                    reply = await self._ask(block, [r["design"] for r in request["requests"]], until)
                else:
                    [reply] = await self._ask(block, [request["design"]], until)
                request = gen.send(reply)
        except StopIteration as end:
            return end.value

    async def after(self, record: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        """Once the study's search has its record: the search for the known better design (or, where the study searched
        itself, what it found there: ``rows``), and the designs judged on new evaluations."""
        if not self.active or "held_s" not in self.state or self.state.get("outcome"):
            return
        try:
            self._save(**await self._found(record or {}, rows))
            if self.log is not None:
                self.log.info("[optimise] %s", _sentence(self.state, self.block, _search._fmt))
        except Exception as e:  # noqa: BLE001 -- the study goes on with its own result
            self._save(outcome="not_tested", why="the test could not run")
            if self.log is not None:
                self.log.warning("[optimise] the search could not be tried on a known better design: %s: %s", type(e).__name__, e)

    async def _found(self, record: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
        until, state = time.monotonic() + self.state["keep_s"], self.state
        case, level, out = case_of(self.named[state["number"]], self.block), state["level"], {}
        if level is not None and any(r["design"] == case["design"] and _search.at_alternative(r["at"], case["block"])
                                     for r in _search.reference_designs(self.block)[0]):
            return {"outcome": "not_tested", "why": "the plan itself gives the search that design"}
        if level is None:
            ends = until - self._again(state["values"])
            sharing = await self._sharing(0.0)
            self._open(state["block"], sharing, ends - time.monotonic())
            try:
                found = await self._search(ends)
            finally:
                wrong = await self._close(max(10.0, 2.0 * float(sharing.get("start_s") or 0.0)))
            if wrong:
                return {"outcome": "not_tested", "why": "a design gave another result when it was computed again on its own"}
            rows = found["rows"]
            own = _search.search_settings(case["block"])
            out = {"evaluations": found["evaluations"], "cut": _cut(record, found["evaluations"]),
                   "coarser": {k: v for k, v in _search.search_settings(state["block"]).items() if v != own[k]}}
        elif level:
            found = next((p for p in (record.get("compared") or {}).get("levels") or []
                          if _search.level_key(p.get("level")) == _search.level_key(level)), {})
            if found.get("same_as"):
                return {"outcome": "not_tested", "why": "the study did not search that setting, which gave another one's results"}
            if found.get("status") == _search.NOT_SEARCHED or not found:
                return {"outcome": "not_tested", "why": "the study's search did not reach that setting in the time allowed"}
        else:
            found = {"best": record.get("best"), **(record.get("evaluations") or {})}
        there = [row for row in rows if _search.level_key(row.get("level")) == _search.level_key(level)]
        tops = _check.candidates(case["block"], there, min(_plan.CHECK_CANDIDATES, int(self.block["evaluation_budget"]["starts"])))
        designs = {"named": case["design"], "baseline": case["block"]["baseline"]["values"],
                   **{f"best {n}": top["design"] for n, top in enumerate(tops)}}
        values = await self._values(case["block"], designs, max(until, time.monotonic() + 30.0 + 2 * self._again(state["values"])),
                                    fresh=True)
        own_best = [(self._beats(v, values["baseline"]), -_search._sign(self.block) * v["value"], k)
                    for k, v in values.items() if k.startswith("best") and v["computed"]]
        best, again = max(own_best)[2] if own_best else None, values
        values = {"named": values["named"], "baseline": values["baseline"], **({"best": values[best]} if best else {})}
        if not all(v["computed"] for v in values.values()):
            return {**out, "outcome": "not_tested", "why": "the designs could not all be computed again"}
        out.update(best=designs.get(best), values=values, stopped_because=found.get("stopped_because"))
        if not self._beats(values["named"], values["baseline"]):
            return {**out, "outcome": "not_better"}
        if best and self._beats(values["best"], values["baseline"]):
            named, own, start = (values[k]["value"] for k in ("named", "best", "baseline"))
            less = self._beats(values["named"], values["best"], counts=False) and (
                not values["baseline"]["ok"] or abs(named - own) > NEAR * abs(named - start))
            return {**out, "outcome": "found_less" if less else "found"}
        if any(k.startswith("best") and not v["computed"] for k, v in again.items()):
            return {**out, "outcome": "not_tested", "why": "a design the search there found could not be computed again"}
        if found.get("stopped_because") not in _search.COMPLETE_STOPS:
            return {**out, "outcome": "not_tested", "why": "the search there did not run to its end in the time allowed"}
        if level is not None and case["widened"]:
            return {**out, "outcome": "not_tested", "why": "that design is outside the ranges the study searched"}
        return {**out, "outcome": "missed"}


def _cut(record: dict[str, Any], made: int) -> list[int]:
    """``[how many of the study's own searches ran out of time before ``made`` evaluations, how many there are, the evaluations
    of the only one]``; empty when none did."""
    levels = [p for p in (record.get("compared") or {}).get("levels") or [] if p.get("evaluations") and not p.get("same_as")]
    whole = record.get("evaluations") or {}
    own = [(p["evaluations"], p.get("stopped_because")) for p in levels] or [(whole.get("search"), whole.get("stopped_because"))]
    short = [n for n, why in own if why == "time" and _search._number(n) and n < made]
    return [len(short), len(own), short[0]] if short else []


def held_s(quest_root: Path) -> int:
    """The seconds of the search's time the test on record took."""
    return int(_json(Path(quest_root) / ".fi" / RECORD).get("held_s") or 0)


# ---- what the paper says -----------------------------------------------------------------------------------------


def _sentence(state: dict[str, Any], block: dict[str, Any], fmt: Any) -> str:
    """What the test showed, in one or two plain sentences with the numbers of FI's record."""
    who = state.get("source") or next((u["source"] for u in state.get("unusable") or []), "a source")
    unit, name = str(block["objective"].get("unit") or ""), block["objective"]["quantity"]
    where = " (at " + ", ".join(f"{k} = {fmt(v)}" for k, v in state["at"].items()) + ")" if state.get("at") else ""
    kind = "a kind of design that does better, of which FI built one" if state.get("chosen") else "a better design"
    values = state.get("values") or {}

    def number(key: str) -> str:
        v = values[key]
        if v["value"] is None:
            return "not computed"
        return fmt(v["value"]) + (f" ± {v['error']:.1g}" if v["error"] else "") + ("" if v["ok"] else ", which breaks a limit")

    outcome = state.get("outcome")
    three = (f"{name} {number('best')}, against {number('named')} for that design and {number('baseline')} for the baseline"
             if "best" in values and outcome in ("found", "found_less", "missed") else
             f"{name} {number('named')} for that design, {number('baseline')} for the baseline"
             if values else "") + (f", in {unit}" if unit else "")
    notes = ["the test searched at coarser numerical settings than the study and computed what it found again at the study's own"
             ] if state.get("coarser") else []
    wide = [f"{k} from {fmt(lo)} to {fmt(hi)}" for k, (lo, hi) in (state.get("widened") or {}).items()]
    if wide:
        notes.append(f"it could use {' and '.join(wide)}, wider than the study's own search" if state.get("level") is None else
                     f"that design needs {' and '.join(wide)}, outside the ranges the study searched")
    if cut := state.get("cut"):
        notes.append(f"the test made {state['evaluations']:,} evaluations; " + (
            f"the study's own search ran out of time after {cut[2]:,}" if cut[1] == 1 else
            f"{cut[0]} of the study's own {cut[1]} searches ran out of time before that many"))
    note = f" ({'; '.join(notes)})" if notes else ""
    start = f"Where {who} reports {kind}{where}, "
    if outcome == "found":
        return f"{start}the same search, not told of it, found one: {three}{note}."
    if outcome == "found_less":
        return (f"{start}the same search, not told of it, found a design better than the baseline but not as good as that one: "
                f"{three}{note}.")
    if outcome == "missed":
        return (f"{start}the same search, not told of it, did not find one: {three}{note}. So a search here that finds nothing "
                "better does not show that nothing better exists.")
    if outcome == "not_better":
        enough = " by as much as the study asks" if _check._threshold(block, 1.0)[0] else ""
        return (f"The design taken from {who}, which reports {kind}{where}, was not better than the baseline here{enough} "
                f"({three}), so the search was not tested on a known better design.")
    if outcome == "not_computed":
        same = next((u["source"] for u in state.get("unusable") or [] if u["why"] == "baseline"), "")
        return (f"The better design {same} reports is the baseline itself, so the search was not tested on a known better design."
                if same and "at" not in state else f"{who} reports {kind}, but it could not be compared with the baseline here"
                             f"{' in the time allowed' if state.get('late') else ''}, so the search was not tested on a known "
                             "better design.")
    if outcome == "not_tested":
        return (f"{who} reports {kind}{where}" + (f" and FI's own evaluation agrees ({three})" if values else "")
                + f", but whether the search finds one there was not tested: {state.get('why')}.")
    return ""


def said(quest_root: Path, block: dict[str, Any], fmt: Any = None) -> tuple[str, list[str]]:
    """``(what the test of the search showed, the better designs the sources report that this search cannot hold, at most
    two)``, for the paper; empty for a study the question was never asked for."""
    fi = Path(quest_root) / ".fi"
    answer, state = load(fi), _json(fi / RECORD)
    if not answer:
        return "", []
    if answer.get("failed"):
        return ("FI could not ask which designs the sources report as better, so the search was not tested on a known better "
                "design."), []
    left = [f"Not covered by this search ({e['source']}): " + " ".join(
        str(e.get(k) or "").strip().rstrip(".")[:400] + "." for k in ("case", "why") if e.get(k)) for e in answer["left_out"][:2]]
    if not answer.get("known_designs"):
        return ("FI found no design in the sources that this search could reach and that is reported as better than the "
                "baseline, so the search was not tested on a known better design."), left
    return _sentence(state, block, fmt or _search._fmt), left


def missed(quest_root: Path) -> bool:
    """The search did not find a better design where one is known."""
    return _json(Path(quest_root) / ".fi" / RECORD).get("outcome") == "missed"
