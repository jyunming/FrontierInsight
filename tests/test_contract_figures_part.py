"""The plan's model is asked what each figure shows when the plan names figures only by file name and FI writes the analysis
(``figures`` part of core/contract_parts.py): FI draws only the figures the contract declares, so a figure named only by file
name was drawn by nobody. The fake model here is a function, never a real one. Neutral made-up study: a pond's algae."""

from __future__ import annotations

import json
import string
from pathlib import Path
from typing import Any

import pytest

from core import analysis_frame as af
from core import contract, contract_parts as cp, receipts

TEMPLATES = {n: string.Template((Path(__file__).parent.parent / "agents" / f"{n}.md").read_text(encoding="utf-8"))
             for n in ("plan_roles", "plan_names", "plan_comparisons", "plan_formulas", "plan_figures")}

PLANNED = ["pond_peak.png (two panels, nutrient 1 and 4: peak algae against temp)",
           "pond_bloom.png (P(bloom) against nutrient for each temp)",
           "pond_gap.png (the difference in peak between the two temps, with its interval)"]

DESIGN: dict[str, Any] = {
    "hypothesis": "h", "method": "Simulate algae growth in a pond and count the peak and whether it blooms.",
    "figures_planned": PLANNED,
    "protocol": {
        "grid": {"nutrient": [1, 2, 4], "temp": [10, 20]},
        "runs_per_setting": 50,
        "metrics": [
            {"id": "algae_peak", "kind": "mean", "estimand": "peak algae count", "unit": "one pond run"},
            {"id": "bloom", "kind": "proportion", "estimand": "P(bloom)", "unit": "one pond run"},
        ],
    },
}
ROLES = {"results": {"algae_peak": {"role": "result", "depends_on": ["nutrient", "temp"], "returned": "each_run"},
                     "bloom": {"role": "result", "depends_on": ["nutrient"], "returned": "each_run"}}}
COMPARE = {"comparisons": [{"result": "algae_peak", "across": "temp", "values": [10, 20], "how": "difference"}]}
GOOD = {"figures": {
    "pond_peak.png": {"shows": ["algae_peak"], "x": "temp", "series": "nutrient", "panels": 2},
    "pond_bloom.png": {"shows": ["bloom"], "x": "nutrient", "series": "temp", "panels": 1},
    "pond_gap.png": {"shows": ["algae_peak", "bloom"], "x": "nutrient", "series": None, "panels": 1}}}
BAD = {"figures": {**GOOD["figures"], "pond_bloom.png": {"shows": ["salinity"], "x": "nutrient", "panels": 1}}}

MARKERS = (("roles", "What kind of number it is"), ("comparisons", "compares between values"),
           ("figures", "FI draws each figure itself"))


class Fake:
    """Answers each part from a queue of replies (a dict is sent as JSON, a string as it is)."""

    def __init__(self, **replies: list[Any]) -> None:
        self.replies, self.prompts = replies, []

    async def __call__(self, prompt: str) -> str:
        part = next(k for k, marker in MARKERS if marker in prompt)
        self.prompts.append((part, prompt))
        reply = self.replies[part].pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)

    def asked(self, part: str) -> int:
        return sum(1 for p, _ in self.prompts if p == part)


def parse(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


async def run(fake: Fake, design: dict[str, Any] = DESIGN, *, fi_analysis: bool = True) -> cp.Outcome:
    return await cp.ask_parts(design, fake, parse, TEMPLATES, fi_analysis=fi_analysis)


def _copy(**changes: Any) -> dict[str, Any]:
    return {**json.loads(json.dumps(DESIGN)), **changes}


@pytest.mark.asyncio
async def test_figures_named_only_by_file_are_asked_and_declared_and_the_gap_goes() -> None:
    before = contract.from_design(cp.strip_fi_keys(DESIGN), fi_analysis=True)
    assert [f.declared for f in before.figures] == [False] * 3
    assert any("only by file name" in g for g in before.gaps)
    fake = Fake(roles=[ROLES], comparisons=[COMPARE], figures=[GOOD])
    out = await run(fake)
    assert [p for p, _ in fake.prompts] == ["roles", "comparisons", "figures"] and out.form == "contract"
    c = contract.from_design(out.design, fi_analysis=True)
    assert [(f.id, f.file, f.shows, f.x, f.series, f.panels, f.declared) for f in c.figures] == [
        ("fig1", "pond_peak.png", ("algae_peak",), "temp", "nutrient", 2, True),
        ("fig2", "pond_bloom.png", ("bloom",), "nutrient", "temp", 1, True),
        ("fig3", "pond_gap.png", ("algae_peak", "bloom"), "nutrient", None, 1, True)]
    assert not any("only by file name" in g for g in c.gaps), c.gaps
    first = fake.prompts[2][1]  # the plan's own words, what may be shown, the settings and the panel limit
    assert "- pond_gap.png: the difference in peak" in first and "- algae_peak:" in first and "algae_peak_by_temp" not in first
    assert "nutrient, temp" in first and f"at most {contract.MAX_PANELS} panel" in first


@pytest.mark.asyncio
async def test_the_declared_figures_reach_the_analysis_plan() -> None:
    out = await run(Fake(roles=[ROLES], comparisons=[COMPARE], figures=[GOOD]))
    plan = af.plan_of(out.design)
    assert {"figure_fig1", "figure_fig2", "figure_fig3"} <= set(af.body_names(plan))
    assert plan["figures"]["fig1"]["file"] == "pond_peak.png"
    older = await run(Fake(roles=[ROLES], comparisons=[COMPARE]), fi_analysis=False)
    assert af.body_names(af.plan_of(older.design)) == []  # what the plan did before: no figure body


@pytest.mark.asyncio
async def test_a_bad_answer_is_sent_back_and_the_second_good_one_kept() -> None:
    fake = Fake(roles=[ROLES], comparisons=[COMPARE], figures=[BAD, GOOD])
    out = await run(fake)
    assert fake.asked("figures") == 2 and out.parts["figures"]["valid"] and out.parts["figures"]["asks"] == 2
    assert "salinity" in fake.prompts[-1][1] and "Your last answer could not be used" in fake.prompts[-1][1]
    assert all(f.declared for f in contract.from_design(out.design, fi_analysis=True).figures)


@pytest.mark.asyncio
async def test_each_fault_of_an_answer_is_named() -> None:
    held = cp.strip_fi_keys(DESIGN)
    asked = cp.figure_faults(held)
    assert list(asked) == ["pond_peak.png", "pond_bloom.png", "pond_gap.png"]
    row = {"shows": ["algae_peak"], "x": "temp", "series": None, "panels": 1}
    problems = cp._check_figures({"pond_peak.png": {**row, "x": "depth", "panels": 9}, "pond_bloom.png": {"shows": []},
                                  "extra.png": row}, asked, held)
    text = " | ".join(problems)
    assert "`depth`" in text and "panels" in text and "`pond_bloom.png`: `shows`" in text
    assert "`pond_gap.png` is not answered" in text and "`extra.png` was not asked about" in text


def _nothing_varies() -> dict[str, Any]:
    """The pond study with one value of each setting: no number can be drawn along a setting."""
    d = _copy()
    d["protocol"]["grid"] = {"nutrient": [2], "temp": [10]}
    return d


@pytest.mark.asyncio
async def test_a_figure_is_dropped_and_said_only_when_the_study_has_nothing_to_draw_along() -> None:
    drop = {"drop": True, "why": "the study varies nothing"}
    answer = {"figures": {n: drop for n in ("pond_peak.png", "pond_bloom.png", "pond_gap.png")}}
    roles = {"results": {k: {**v, "depends_on": []} for k, v in ROLES["results"].items()}}
    out = await run(Fake(roles=[roles], comparisons=[{"comparisons": []}], figures=[answer]), _nothing_varies())
    assert contract.from_design(out.design, fi_analysis=True).figures == () and out.parts["figures"]["valid"]
    assert any("pond_gap.png" in n and "the study varies nothing" in n for n in out.notes)


@pytest.mark.asyncio
async def test_a_model_cannot_drop_a_figure_while_the_study_has_numbers_to_draw() -> None:
    """The failure: a model said three figures could not be drawn although the study reports numbers along its settings; FI
    took them out and the paper had none. A drop is refused, the model is told what the study reports, and the answer that
    says what each figure shows is kept."""
    drop = {"drop": True, "why": "the interval is not reported"}
    answer = {"figures": {**GOOD["figures"], "pond_gap.png": drop}}
    fake = Fake(roles=[ROLES], comparisons=[COMPARE], figures=[answer, GOOD])
    out = await run(fake)
    assert fake.asked("figures") == 2 and "does not drop a figure on a model's word" in fake.prompts[-1][1]
    c = contract.from_design(out.design, fi_analysis=True)
    assert [(f.file, f.declared) for f in c.figures] == [("pond_peak.png", True), ("pond_bloom.png", True), ("pond_gap.png", True)]
    assert not any("cannot be drawn" in n for n in out.notes)


@pytest.mark.asyncio
async def test_a_model_that_keeps_dropping_leaves_the_figures_in_the_plan_by_name_and_says_so() -> None:
    drop = {"drop": True, "why": "no"}
    answer = {"figures": {n: drop for n in ("pond_peak.png", "pond_bloom.png", "pond_gap.png")}}
    fake = Fake(roles=[ROLES], comparisons=[COMPARE], figures=[answer] * cp.MAX_ASKS)
    out = await run(fake)
    c = contract.from_design(out.design, fi_analysis=True)
    assert [f.file.split(" (")[0] for f in c.figures] == ["pond_peak.png", "pond_bloom.png", "pond_gap.png"]
    assert [f.declared for f in c.figures] == [False] * 3 and any("only by file name" in g for g in c.gaps)


NAMED = [{"id": "bloom_days", "answer": "result", "what": "days of bloom in a run"},
         {"id": "peak_ratio", "answer": "result", "what": "peak algae against the start"},
         {"id": "growth_theory", "answer": "reference", "equation": "E1"}]


@pytest.mark.asyncio
async def test_a_number_the_plan_names_as_returned_is_declared_when_a_figure_shows_it() -> None:
    """The plan said its study returns `bloom_days` and `peak_ratio` for each setting but did not list them among its numbers, so
    no figure could show them and a model dropped the figures. Now the figure may show one and FI declares it as a result."""
    d = _copy()
    d["protocol"]["named_results"] = json.loads(json.dumps(NAMED))
    answer = {"figures": {
        "pond_peak.png": {"shows": ["peak_ratio"], "x": "temp", "series": "nutrient", "panels": 1},
        "pond_bloom.png": {"shows": ["bloom_days", "bloom"], "x": "nutrient", "series": None, "panels": 1},
        "pond_gap.png": {"drop": True, "why": "needs a number the study does not report"}}}
    fake = Fake(roles=[ROLES], comparisons=[COMPARE], figures=[answer, {"figures": {**answer["figures"], "pond_gap.png": {
        "shows": ["algae_peak"], "x": "temp", "series": None, "panels": 1}}}])
    out = await run(fake, d)
    assert "- bloom_days: days of bloom in a run (the plan names it as returned" in fake.prompts[-1][1]
    c = contract.from_design(out.design, fi_analysis=True)
    assert [f.file for f in c.figures] == ["pond_peak.png", "pond_bloom.png", "pond_gap.png"] and all(f.declared for f in c.figures)
    got = {r.id: r for r in c.results}
    assert got["peak_ratio"].returned == "afterwards" and got["peak_ratio"].depends_on == ("temp", "nutrient")
    assert got["bloom_days"].role == "result" and got["bloom_days"].depends_on == ("nutrient",)
    assert [n["id"] for n in out.design["protocol"]["named_results"]] == ["growth_theory"]  # only what a figure shows is declared
    assert out.form == "contract" and not any("left out" in g for g in c.gaps)


@pytest.mark.asyncio
async def test_a_model_that_never_answers_usably_leaves_the_figures_out_alone_and_nothing_stops() -> None:
    fake = Fake(roles=[ROLES], comparisons=[COMPARE], figures=["no json at all", BAD, {"figures": {}}])
    out = await run(fake)
    assert fake.asked("figures") == cp.MAX_ASKS and not out.parts["figures"]["valid"]
    assert out.form == "contract" and "parts_left_out" not in out.design["protocol"]
    c = contract.from_design(out.design, fi_analysis=True)
    assert [f.declared for f in c.figures] == [False] * 3 and any("only by file name" in g for g in c.gaps)
    assert any("pond_peak.png" in n and "did not say" in n for n in out.notes)
    assert af.body_names(af.plan_of(out.design)) == []


@pytest.mark.asyncio
async def test_without_fis_analysis_no_figure_question_is_asked() -> None:
    fake = Fake(roles=[ROLES], comparisons=[COMPARE])
    out = await run(fake, fi_analysis=False)
    assert fake.asked("figures") == 0 and "figures" not in out.parts and out.form == "contract"
    assert "figures" not in out.design["protocol"]


@pytest.mark.asyncio
async def test_figures_already_declared_are_not_asked_about() -> None:
    declared = [{"file": "a.png", "shows": ["algae_peak"], "x": "temp"}, {"file": "b.png", "shows": ["bloom"], "x": "nutrient"}]
    design = _copy()
    design["protocol"]["figures"] = declared
    fake = Fake(roles=[ROLES], comparisons=[COMPARE])
    out = await run(fake, design)
    assert fake.asked("figures") == 0 and "figures" not in out.parts
    assert [f.declared for f in contract.from_design(out.design, fi_analysis=True).figures] == [True, True]
    none = Fake(roles=[ROLES], comparisons=[COMPARE])
    await run(none, _copy(figures_planned=[]))
    assert none.asked("figures") == 0


@pytest.mark.asyncio
async def test_a_plan_with_some_figures_declared_keeps_them_and_asks_only_about_the_rest() -> None:
    design = _copy()
    design["protocol"]["figures"] = [{"file": "a.png", "shows": ["algae_peak"], "x": "temp"}, "b.png (bloom against nutrient)"]
    answer = {"figures": {"b.png": {"shows": ["bloom"], "x": "nutrient", "series": None, "panels": 1}}}
    fake = Fake(roles=[ROLES], comparisons=[COMPARE], figures=[answer])
    out = await run(fake, design)
    assert "a.png" not in fake.prompts[-1][1].split("The figures, each")[1].split("What a figure may show")[0]
    c = contract.from_design(out.design, fi_analysis=True)
    assert [(f.id, f.file, f.declared) for f in c.figures] == [("fig1", "a.png", True), ("fig2", "b.png", True)]


@pytest.mark.asyncio
async def test_the_audits_verdict_covers_the_design_after_the_figures_are_answered() -> None:
    """The answer is FI's, not the study the audit judged: the design core is the plan's, with the figures as it wrote them,
    and a model's own mark for the answer is dropped."""
    out = await run(Fake(roles=[ROLES], comparisons=[COMPARE], figures=[GOOD]))
    assert "figure_declarations" in out.design["protocol"] and "figures" not in out.design["protocol"]
    assert out.design["figures_planned"] == PLANNED  # the plan's own list is never rewritten
    assert receipts.design_core(out.design) == receipts.design_core(DESIGN)
    both = _copy()
    both["protocol"]["figures"] = ["x.png (shows algae)"]
    again = await run(Fake(roles=[ROLES], comparisons=[COMPARE], figures=[{"figures": {"x.png": GOOD["figures"]["pond_peak.png"]}}]),
                      both)
    assert receipts.design_core(again.design) == receipts.design_core(both)
    assert "figure_declarations" not in cp.strip_fi_keys(out.design)["protocol"]
    assert again.design["protocol"]["figures"] == ["x.png (shows algae)"]


# --- the redesign, the plan file, the file names, the axes ---------------------------------------------------------------------
def _planned_protocol() -> dict[str, Any]:
    """The plan's protocol after the plan step answered the figures of DESIGN (as the plan file holds it)."""
    p = json.loads(json.dumps(DESIGN["protocol"]))
    for m in p["metrics"]:
        m.update(ROLES["results"][m["id"]])
    return {**p, "form": "contract", "figure_declarations": json.loads(json.dumps(GOOD["figures"]))}


def _redesign_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: list[str], answer: Any) -> Any:
    from core.config import ExecutionConfig
    from tests.test_contract_parts import _engine

    engine = _engine(tmp_path)
    monkeypatch.setattr("core.plan.load_design", lambda root: ({"hypothesis": "h", "protocol": _planned_protocol()}, None))
    engine.config.execution = ExecutionConfig(sandbox="venv", split_analysis=True, code_skeleton=True)
    engine._client = object()  # type: ignore[assignment]
    engine._prompts = TEMPLATES

    async def chat(prompt: str, **kw: Any) -> str:
        asked.append(prompt)
        return json.dumps(answer)

    monkeypatch.setattr(engine, "_chat", chat)
    return engine


def _redraft(**changes: Any) -> dict[str, Any]:
    """A redesign: its own grid, metrics (with roles) and figures, none of the plan's declarations."""
    protocol = {"grid": {"nutrient": [1, 2, 4], "temp": [10, 20]}, "runs_per_setting": 50,
                "metrics": [{**m, **ROLES["results"][m["id"]]} for m in DESIGN["protocol"]["metrics"]]}
    return {"hypothesis": "h", "method": "m", "protocol": protocol, **changes}


@pytest.mark.asyncio
async def test_a_redesign_that_keeps_the_figures_inherits_their_declarations_and_asks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []
    engine = _redesign_engine(tmp_path, monkeypatch, asked, {})
    state = {"design": {}, "iteration": 1}
    design = engine._inherit_plan_parts(state, _redraft(figures_planned=list(PLANNED)), iteration=1)
    assert set(design["protocol"]["figure_declarations"]) == {"pond_peak.png", "pond_bloom.png", "pond_gap.png"}
    design = await engine._ask_figures_of_a_redesign(state, design)
    assert asked == []
    c = contract.from_design(design, fi_analysis=True)
    assert [f.declared for f in c.figures] == [True] * 3 and not any("only by file name" in g for g in c.gaps)
    assert {"figure_fig1", "figure_fig2", "figure_fig3"} <= set(af.body_names(af.plan_of(design)))


@pytest.mark.asyncio
async def test_a_redesign_with_its_own_figures_has_the_new_ones_asked_and_declared_and_the_gone_ones_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []
    new = {"figures": {"pond_new.png": {"shows": ["bloom"], "x": "temp", "series": "nutrient", "panels": 1}}}
    engine = _redesign_engine(tmp_path, monkeypatch, asked, new)
    state = {"design": {}, "iteration": 1}
    own = ["pond_peak.png (peak against temp)", "pond_new.png (bloom against temp for each nutrient)"]
    design = engine._inherit_plan_parts(state, _redraft(figures_planned=own), iteration=1)
    design = await engine._ask_figures_of_a_redesign(state, design)
    assert len(asked) == 1 and "- pond_new.png:" in asked[0] and "- pond_peak.png:" not in asked[0]
    c = contract.from_design(design, fi_analysis=True)
    assert [(f.id, f.file, f.declared) for f in c.figures] == [("fig1", "pond_peak.png", True), ("fig2", "pond_new.png", True)]
    assert set(design["protocol"]["figure_declarations"]) == {"pond_peak.png", "pond_new.png"}  # the files no longer planned are gone
    assert design["figures_planned"] == own


@pytest.mark.asyncio
async def test_a_redesign_whose_old_declaration_no_longer_fits_has_that_figure_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []
    again = {"figures": {"pond_peak.png": {"shows": ["algae_peak"], "x": "nutrient", "series": None, "panels": 1},
                         "pond_bloom.png": {"shows": ["bloom"], "x": "nutrient", "series": None, "panels": 1}}}
    engine = _redesign_engine(tmp_path, monkeypatch, asked, again)
    state = {"design": {}, "iteration": 1}
    redraft = _redraft(figures_planned=list(PLANNED[:2]))
    redraft["protocol"]["grid"] = {"nutrient": [1, 2, 4], "light": [1, 2]}  # `temp` is gone: the figure that used it cannot stand
    design = engine._inherit_plan_parts(state, redraft, iteration=1)
    design = await engine._ask_figures_of_a_redesign(state, design)
    assert len(asked) == 1 and "- pond_peak.png:" in asked[0] and "- pond_bloom.png:" in asked[0]
    c = contract.from_design(design, fi_analysis=True)
    assert [f.file for f in c.figures] == ["pond_peak.png", "pond_bloom.png"] and all(f.declared for f in c.figures)
    assert c.figures[0].x == "nutrient" and c.figures[0].series is None  # the old declaration used `temp`, which is gone


@pytest.mark.asyncio
async def test_a_redesign_is_not_asked_when_fi_does_not_write_the_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.config import ExecutionConfig

    asked: list[str] = []
    engine = _redesign_engine(tmp_path, monkeypatch, asked, {})
    state = {"design": {}, "iteration": 1}
    redraft = _redraft(figures_planned=["pond_new.png (x)"])
    redraft["protocol"]["form"] = "contract"
    engine.config.execution = ExecutionConfig(sandbox="venv", split_analysis=True, code_skeleton=False)
    assert await engine._ask_figures_of_a_redesign(state, redraft) == redraft and asked == []


def test_the_declarations_survive_the_plan_file_and_the_plans_own_figures_are_what_is_drawn() -> None:
    from core import plan

    protocol = _planned_protocol()
    text = plan.render("Algae", {}, {**DESIGN, "protocol": protocol, "plan": {}}, [])
    parsed = plan.parse(text).design
    assert parsed["protocol"]["figure_declarations"] == protocol["figure_declarations"]
    assert parsed["figures_planned"] == PLANNED
    assert [f.declared for f in contract.from_design(parsed, fi_analysis=True).figures] == [True] * 3
    # a person adds a figure and removes two in plan.md: the plan's list decides which are drawn
    edited = {**parsed, "figures_planned": [PLANNED[0], "pond_extra.png (anything)"]}
    c = contract.from_design(edited, fi_analysis=True)
    assert [(f.file, f.declared) for f in c.figures][0] == ("pond_peak.png", True)
    assert c.figures[1].declared is False and len(c.figures) == 2
    assert list(cp.figure_faults(edited)) == ["pond_extra.png"]


def test_a_planned_figure_has_one_file_name_everywhere_it_is_matched() -> None:
    from core import engine as eng

    assert contract.figure_file("pond_peak.png (two panels, nutrient 1 and 4)") == "pond_peak.png"
    assert contract.figure_file("figures/pond_peak.png (two panels)") == "pond_peak.png"
    assert contract.figure_file("figures\\pond_peak.png") == "pond_peak.png"
    assert contract.figure_file("my pond.png (a title with words)") == "my pond.png"
    assert contract.figure_file({"file": "out/a.png"}) == "a.png" and contract.figure_file("") == ""
    state = {"design": {"figures_planned": ["figures/pond_peak.png (two panels)", "pond_gap.png"]},
             "figures": ["figures/pond_peak.png"], "figure_records": {}}
    assert eng._planned_figure_order(state) == ["pond_peak.png"]
    declared = contract.from_design({"protocol": {**_planned_protocol()},
                                     "figures_planned": ["figures/pond_peak.png (two panels)"]}, fi_analysis=True)
    assert [f.file for f in declared.figures] == ["pond_peak.png"]  # saved under its base name, in the figures folder


def test_an_axis_must_be_another_setting_than_x_with_more_than_one_value() -> None:
    held = cp.strip_fi_keys(DESIGN)
    held["protocol"]["grid"]["light"] = [3]  # one value
    asked = {"a.png": "", "b.png": "", "c.png": ""}
    base = {"shows": ["algae_peak"], "panels": 1}
    problems = cp._check_figures({"a.png": {**base, "x": "temp", "series": "temp"}, "b.png": {**base, "x": "light"},
                                  "c.png": {**base, "series": "temp"}}, asked, held)
    text = " | ".join(problems)
    assert "`a.png`: `series` must be another setting than `x`" in text
    assert "`b.png`: `x` is `light`, which has one value" in text
    assert "`c.png`: `x` is the setting the figure is drawn along" in text
    assert cp._check_figures({n: {**base, "x": "temp", "series": "nutrient"} for n in asked}, asked, held) == []


@pytest.mark.asyncio
async def test_figures_are_not_asked_when_the_roles_could_not_be_used() -> None:
    fake = Fake(roles=["no json", "no json", "no json"], comparisons=[COMPARE])
    out = await run(fake)
    assert fake.asked("figures") == 0 and out.form == "older"


# --- after the freeze, a plan a person edited, file names ------------------------------------------------------------------------
def _frozen_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: list[str], answer: Any) -> Any:
    from core import frozen_protocol as fp

    engine = _redesign_engine(tmp_path, monkeypatch, asked, answer)
    engine.quest_root.mkdir(parents=True, exist_ok=True)
    fp.freeze(engine.quest_root, _planned_protocol(), approved_by="test", source="test")
    return engine


def test_the_declarations_are_not_part_of_what_the_freeze_hashes_and_a_protocol_without_them_hashes_as_it_did() -> None:
    import hashlib

    from core import frozen_protocol as fp

    plain = {"grid": {"nutrient": [1, 2]}, "runs_per_setting": 5}
    old_way = hashlib.sha256(json.dumps(plain, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                        default=str).encode("utf-8")).hexdigest()
    assert fp.sha256(plain) == old_way  # a protocol without the key: the hash every existing quest froze with
    assert fp.sha256({**plain, "figure_declarations": {"a.png": {"shows": ["x"]}}}) == old_way
    assert fp.sha256({**plain, "figures": ["a.png"]}) != old_way  # anything else is still frozen
    assert fp.sha256([{"figure_declarations": 1}]) != fp.sha256([{}])  # only the top-level key of a protocol is left out


@pytest.mark.asyncio
async def test_a_redesign_after_the_freeze_gets_its_new_figure_declared_and_drawn_and_the_frozen_hash_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import frozen_protocol as fp

    asked: list[str] = []
    new = {"figures": {"pond_new.png": {"shows": ["bloom"], "x": "temp", "series": "nutrient", "panels": 1}}}
    engine = _frozen_engine(tmp_path, monkeypatch, asked, new)
    before = fp.load(engine.quest_root)
    assert before is not None and "problem" not in before
    previous = {"hypothesis": "h", "figures_planned": list(PLANNED), "protocol": _planned_protocol()}
    state = {"design": previous, "iteration": 2}
    # the redesign renames one figure and adds one; it also tries to change the study (a run count): the frozen protocol stands
    own = [PLANNED[0], "pond_new.png (bloom against temp for each nutrient)"]
    redraft = _redraft(figures_planned=own)
    redraft["protocol"] = {**redraft["protocol"], "runs_per_setting": 9999}
    held = engine._hold_design_to_frozen(state, redraft)
    assert held["protocol"]["runs_per_setting"] == 50 and fp.sha256(held["protocol"]) == before["sha256"]
    design = await engine._ask_figures_of_a_redesign(state, held)
    assert len(asked) == 1 and "- pond_new.png:" in asked[0] and "- pond_peak.png:" not in asked[0]
    c = contract.from_design(design, fi_analysis=True)
    assert [(f.id, f.file, f.declared) for f in c.figures] == [("fig1", "pond_peak.png", True), ("fig2", "pond_new.png", True)]
    assert {"figure_fig1", "figure_fig2"} <= set(af.body_names(af.plan_of(design)))
    assert design["protocol"]["runs_per_setting"] == 50  # the answer touched the figures and nothing else of the protocol
    after = fp.load(engine.quest_root)
    assert after == before and "problem" not in after  # the frozen record is as it was
    assert fp.sha256(design["protocol"]) == before["sha256"]
    # the next redesign (the design in the state is this one) keeps what was asked and asks nothing more
    again = engine._hold_design_to_frozen({"design": design, "iteration": 3}, _redraft(figures_planned=own))
    again = await engine._ask_figures_of_a_redesign({"design": design, "iteration": 3}, again)
    assert len(asked) == 1 and [f.declared for f in contract.from_design(again, fi_analysis=True).figures] == [True, True]
    # the protocol the checks read is the frozen one with the declarations of the design in force
    block = engine._protocol_block({"design": design, "iteration": 3})
    assert block is not None and fp.sha256(block) == before["sha256"] and "pond_new.png" in block["figure_declarations"]


@pytest.mark.asyncio
async def test_a_person_adding_a_figure_in_plan_md_has_it_asked_once_and_the_answer_written_to_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import plan

    asked: list[str] = []
    new = {"figures": {"pond_extra.png": {"shows": ["algae_peak"], "x": "nutrient", "series": "temp", "panels": 1}}}
    engine = _redesign_engine(tmp_path, monkeypatch, asked, new)
    state = {"design": {}, "iteration": 0}
    protocol = _planned_protocol()
    edited = {**DESIGN, "figures_planned": [*PLANNED, "pond_extra.png (anything)"], "protocol": protocol}
    engine.quest_root.mkdir(parents=True, exist_ok=True)
    path = plan.plan_path(engine.quest_root)
    path.write_text(plan.render("Algae", {}, {**edited, "plan": {}}, []), encoding="utf-8")
    design = plan.parse(path.read_text(encoding="utf-8")).design
    sha = plan.sha256(path.read_text(encoding="utf-8"))
    design, sha2 = await engine._ask_figures_of_an_edited_plan(state, design, sha)
    assert len(asked) == 1 and "- pond_extra.png:" in asked[0] and sha2 != sha
    assert sha2 == plan.sha256(path.read_text(encoding="utf-8"))
    assert [f.declared for f in contract.from_design(design, fi_analysis=True).figures] == [True] * 4
    # a resume reads plan.md: the answer is there and nothing is asked again
    again = plan.parse(path.read_text(encoding="utf-8")).design
    assert "pond_extra.png" in again["protocol"]["figure_declarations"]
    again, sha3 = await engine._ask_figures_of_an_edited_plan(state, again, sha2)
    assert len(asked) == 1 and sha3 == sha2


def test_a_planned_name_without_an_extension_is_kept_whole_and_a_decimal_is_not_an_extension() -> None:
    names = [contract.figure_file(s) for s in ("Figure 1 (main result)", "Figure 2 (the other)")]
    assert names == ["Figure 1", "Figure 2"]  # two figures stay two
    assert contract.figure_file("fig.png shows x against y at 0.25") == "fig.png"
    assert contract.figure_file("plot at 0.25 (x against y)") == "plot at 0.25"
    assert contract.figure_file("plot 0.25") == "plot 0.25"
    assert contract.figure_file("figures/Figure 3 (b)") == "Figure 3"
    from core import code_review

    design = {"protocol": {}, "figures_planned": ["Figure 1 (a)", "Figure 2 (b)"]}
    found = [r for r in code_review.requirements(design, {}) if "planned figure" in str(r)]
    assert len(found) == 2  # the two figures are two requirements, not one


@pytest.mark.parametrize("planned, says", [
    ("pond.png: algae peak against nutrient, one line per depth", "algae peak against nutrient, one line per depth"),
    ("figures/pond.png (algae peak against nutrient, at 0.25 m)", "algae peak against nutrient, at 0.25 m"),
    ("pond.png shows the peak (per run) against nutrient.", "shows the peak (per run) against nutrient"),
    ("pond.png (a) and (b) share the axis", "(a) and (b) share the axis"), ("pond.png (a) and (b)", "(a) and (b)"),
    ("my pond.png: peak against nutrient", "peak against nutrient"), ("pond.png - peak against nutrient", "peak against nutrient"),
    ("pond.png: -5 to 5 degrees against time", "-5 to 5 degrees against time"), ("pond.png: - 5 degrees", "- 5 degrees"),
    ("my pond.png shows the peak", "shows the peak"),
    ("pond.png", ""), ("", ""), ({"file": "a.png", "shows": ["algae_peak"]}, ""), ({"file": "a.png", "shows": "the peak"}, "the peak")])
def test_what_the_plan_says_a_figure_shows_is_read_apart_from_its_name(planned: Any, says: str) -> None:
    assert contract.figure_says(planned) == says


def test_the_code_reader_is_asked_whether_a_figure_shows_what_the_plan_says() -> None:
    from core import code_review

    design = {"protocol": {}, "figures_planned": ["pond.png: algae peak against nutrient, one line per depth", "raw.png"]}
    asked = [r["text"] for r in code_review.requirements(design, {}) if r["kind"] == "figure"]
    assert asked == ["the script draws the planned figure pond.png: algae peak against nutrient, one line per depth",
                     "the script draws the planned figure raw.png"]
    long = "algae peak against nutrient, " + "one line per depth and basin, " * 9 + "published bound as a dashed line"
    asked = [r["text"] for r in code_review.requirements({"protocol": {}, "figures_planned": [f"pond.png: {long}"]}, {})]
    assert 250 < len(long) < 340 and asked[0].endswith("published bound as a dashed line")  # the end is not cut off


def test_a_figure_with_a_sentence_is_matched_by_its_file_name() -> None:
    from core import contract_parts, engine_base

    design = {"protocol": {}, "figures_planned": ["pond.png: algae peak against nutrient", "raw.png"]}
    state: Any = {"design": design, "figures": ["figures/raw.png", "figures/pond.png"], "figure_records": {}}
    assert engine_base._planned_figure_order(state) == ["pond.png", "raw.png"]
    assert [contract.figure_file(f.file) for f in contract.from_design(design).figures] == ["pond.png", "raw.png"]
    assert contract_parts.figure_faults(design) == {"pond.png": "algae peak against nutrient", "raw.png": "raw.png"}


def test_a_file_name_with_a_space_is_read_apart_from_its_sentence() -> None:
    assert contract.figure_file("figures/my pond.png: peak against nutrient") == "my pond.png"
    assert contract.figure_file("my pond.png") == "my pond.png"


async def test_an_answer_given_for_another_sentence_of_the_plan_is_asked_again_and_stands_until_then() -> None:
    first = await run(Fake(roles=[ROLES], comparisons=[COMPARE], figures=[GOOD]))
    design = first.design
    assert cp.figure_faults(design) == {}
    edited = {**design, "figures_planned": ["pond_peak.png (peak algae against nutrient)", *PLANNED[1:]]}
    assert cp.figure_faults(edited) == {"pond_peak.png": "peak algae against nutrient"}
    assert all(f.declared for f in contract.from_design(edited).figures)  # drawn as answered before until it is answered
    bare = (await run(Fake(roles=[ROLES], comparisons=[COMPARE], figures=[GOOD]),
                      {**DESIGN, "figures_planned": ["pond_peak.png", *PLANNED[1:]]})).design
    assert cp.figure_faults(bare) == {}  # answered when the plan had a file name only, then given a sentence
    assert set(cp.figure_faults({**bare, "figures_planned": edited["figures_planned"]})) == {"pond_peak.png"}
    old = json.loads(json.dumps(edited))
    for d in old["protocol"]["figure_declarations"].values():
        d.pop("planned")  # a study stored before the sentence was kept is not asked again
    assert cp.figure_faults(old) == {}


def test_a_models_own_figure_with_a_folder_is_read_under_its_base_name() -> None:
    d = {"protocol": {"form": "contract", "grid": {"nutrient": [1, 2]}, "metrics": [{"id": "algae_peak", "kind": "mean"}],
                      "figures": [{"file": "figures/a.png", "shows": ["algae_peak"], "x": "nutrient"}]}}
    assert [f.file for f in contract.from_design(d).figures] == ["a.png"]


def test_the_figures_prompt_tells_what_the_trial_record_holds_from_the_frames_own_table() -> None:
    """The model that may drop a figure is told the per-trial reads FI serves, taken from the frame's `Table` class: a figure
    needing each trial's value of a reported number is not one the study cannot draw."""
    from core import skeleton

    reads = skeleton.table_reads()
    assert reads and any(line.startswith("- `table.values(name, key)`") for line in reads)
    faults = {"pond_pairs.png": "peak against bloom for each trial"}
    prompt = cp._figures_prompt(TEMPLATES, {**DESIGN, "protocol": {**DESIGN["protocol"], "form": "contract"}}, faults, [], "")
    assert "$record" not in prompt
    assert all(line in prompt for line in reads)
    assert prompt.index(reads[0]) < prompt.index("pond_pairs.png")


def test_a_figure_may_use_a_result_every_trial_returns_as_its_x_and_nothing_else() -> None:
    import asyncio

    ok = {"figures": {**GOOD["figures"], "pond_pairs.png": {"shows": ["bloom"], "x": "algae_peak", "series": "temp", "panels": 1}}}
    planned = [*PLANNED, "pond_pairs.png (peak against bloom, a point for each trial)"]
    design = _copy(figures_planned=planned)
    fake = Fake(roles=[ROLES], comparisons=[COMPARE], figures=[ok])
    out = asyncio.run(run(fake, design))
    assert out.parts["figures"]["valid"], out.parts["figures"]["problems"]
    assert "every trial returns (algae_peak, bloom)" in fake.prompts[-1][1]
    # a worked-out quantity on an axis, or a result that is not returned in each run, is still refused
    asked = {"pond_pairs.png": "x"}
    row = ok["figures"]["pond_pairs.png"]
    assert cp._check_figures({"pond_pairs.png": row}, asked, out.design) == []
    for bad in ({**row, "x": "salinity"}, {**row, "shows": ["algae_peak"], "x": "algae_peak", "series": "algae_peak"}):
        assert cp._check_figures({"pond_pairs.png": bad}, asked, out.design)


def _record_design(compared: bool) -> dict[str, Any]:
    metric = {"id": "algae_peak", "kind": "mean", "estimand": "peak algae count", "unit": "one pond run", "role": "result",
              "returned": "each_run", "depends_on": ["nutrient", "dose"] if compared else ["nutrient"],
              "known_value": {"true_value": 5.0, "estimate": "peak_hat", "standard_error": "peak_se",
                              "interval": ["peak_lo", "peak_hi"], "level": 0.95}}
    protocol = {"grid": {"nutrient": [1, 2, 4]}, "runs_per_setting": 50, "metrics": [metric,
                {"id": "bloom", "kind": "proportion", "estimand": "P(bloom)", "unit": "one pond run", "role": "result",
                 "returned": "each_run", "depends_on": ["nutrient"]}]}
    if compared:
        protocol["in_each_run"] = {"dose": ["low", "high"]}
    return {**DESIGN, "protocol": protocol}


def test_the_figures_prompt_names_the_values_a_run_compares_inside_it_and_how_to_read_them() -> None:
    """A result compared inside each run is recorded for each value: the figures part is told which values and the calls that read
    them (a plan's model once dropped a figure because it believed the record had no values for one of them), and that the
    plan's true value and interval make `table.coverage` serve the result."""
    lines = cp._record_reads(_record_design(True))
    level = [x for x in lines if x.startswith("- `algae_peak`")]
    assert len(level) == 1 and "`dose` (low, high)" in level[0] and "table.level_rows(name, key)" in level[0]
    assert "`bloom`" not in level[0]
    assert any(x.startswith("- `table.coverage(name, key, dose=value)`") and "`algae_peak`" in x for x in lines)


def test_a_plan_that_compares_nothing_inside_a_run_gets_no_per_value_line() -> None:
    lines = cp._record_reads(_record_design(False))
    assert not any("level_rows" in x for x in lines)
    assert any(x.startswith("- `table.coverage(name, key)`") for x in lines)  # no value to give: the plain call
    assert [x for x in lines if "coverage" not in x] == _skeleton_reads()


def _skeleton_reads() -> list[str]:
    from core import skeleton

    return skeleton.table_reads()


@pytest.mark.asyncio
async def test_after_the_freeze_a_figure_is_not_offered_a_number_the_plan_only_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The frozen protocol cannot gain a result, so a redesign's figure is not offered one; the names stay in the plan."""
    from core import frozen_protocol as _frozen

    asked: list[str] = []
    engine = _redesign_engine(tmp_path, monkeypatch, asked, {"figures": {"pond_new.png": {
        "shows": ["bloom"], "x": "temp", "series": None, "panels": 1}}})
    monkeypatch.setattr(_frozen, "protocol_of", lambda root: _planned_protocol())
    redraft = _redraft(figures_planned=["pond_new.png (bloom against temp)"])
    redraft["protocol"].update(form="contract", named_results=json.loads(json.dumps(NAMED)))
    design = await engine._ask_figures_of_a_redesign({"design": {}, "iteration": 1}, redraft)
    assert asked and "bloom_days" not in asked[0]
    assert [n["id"] for n in design["protocol"]["named_results"]] == ["bloom_days", "peak_ratio", "growth_theory"]
    assert [m["id"] for m in design["protocol"]["metrics"]] == ["algae_peak", "bloom"]


def _inside_design(depends: list[str], *, grid: bool = True, derived: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The pond study with a `dose` every run goes through together; `algae_peak` changes with the settings in ``depends``."""
    metrics = [{"id": "algae_peak", "kind": "mean", "estimand": "peak algae count", "unit": "one pond run", "role": "result",
                "returned": "each_run", "depends_on": depends},
               {"id": "bloom", "kind": "proportion", "estimand": "P(bloom)", "unit": "one pond run", "role": "result",
                "returned": "each_run", "depends_on": ["nutrient"] if grid else []}]
    protocol = {"grid": {"nutrient": [1, 2, 4] if grid else [2]}, "runs_per_setting": 50, "metrics": metrics,
                "in_each_run": {"dose": ["low", "high"]}, **({"derived": derived} if derived else {})}
    return {**DESIGN, "protocol": protocol}


def test_a_figure_along_a_setting_every_run_goes_through_needs_a_number_recorded_for_each_of_its_values() -> None:
    """The failure: a plan drew its three figures along a setting every run goes through together while every number they
    showed was recorded once per run; the plan was accepted and the paper had none of them. FI's own record decides it."""
    held = _inside_design(["nutrient"])  # `algae_peak` does not change with `dose`: one number per run
    asked = {"a.png": ""}
    row = {"shows": ["algae_peak"], "x": "dose", "panels": 1}
    problems = cp._check_figures({"a.png": row}, asked, held)
    assert len(problems) == 1 and "`x` is `dose`, which every run goes through together" in problems[0]
    assert "does not declare that `algae_peak` changes with it" in problems[0] and "draw it along nutrient" in problems[0]
    # A result whose settings the plan never declared is not judged: nothing says how it is returned.
    unsaid = _inside_design(["nutrient"])
    del unsaid["protocol"]["metrics"][0]["depends_on"]
    assert cp._check_figures({"a.png": row}, asked, unsaid) == [] and "algae_peak" in cp._per_value(unsaid)["dose"]
    # The same figure along the setting the runs differ in, or with `dose` as its lines, is accepted as it was.
    assert cp._check_figures({"a.png": {**row, "x": "nutrient"}}, asked, held) == []
    assert cp._check_figures({"a.png": {**row, "x": "nutrient", "series": "dose"}}, asked, held) == []
    # A result the plan declares to change with it is recorded for each value: the figure is accepted as it was.
    assert cp._check_figures({"a.png": row}, asked, _inside_design(["nutrient", "dose"])) == []


def test_a_quantity_worked_out_from_a_number_recorded_for_each_value_can_be_drawn_along_that_setting() -> None:
    asked = {"a.png": ""}
    row = {"shows": ["peak_gain"], "x": "dose", "panels": 1}
    worked = [{"id": "peak_gain", "inputs": ["algae_peak"]}]
    assert cp._check_figures({"a.png": row}, asked, _inside_design(["nutrient", "dose"], derived=worked)) == []
    problems = cp._check_figures({"a.png": row}, asked, _inside_design(["nutrient"], derived=worked))
    assert len(problems) == 1 and "does not declare that `peak_gain` changes with it" in problems[0]
    # A quantity the study's own function works out, with no inputs named, is not judged.
    own = [{"id": "peak_gain"}]
    assert cp._check_figures({"a.png": row}, asked, _inside_design(["nutrient"], derived=own)) == []
    # A quantity worked out in two steps follows the number it starts from.
    steps = [{"id": "peak_gain", "inputs": ["peak_log"]}, {"id": "peak_log", "inputs": ["algae_peak"]}]
    assert cp._per_value(_inside_design(["nutrient", "dose"], derived=steps))["dose"] == ["algae_peak", "peak_gain", "peak_log"]
    assert cp._per_value(_inside_design(["nutrient"], derived=steps))["dose"] == []


def test_a_study_that_varies_only_what_every_run_goes_through_is_sent_to_a_figure_of_one_number_against_another() -> None:
    """Such a study still has figures to draw: each trial's pair of two numbers. A drop stays refused, as it was."""
    held = _inside_design([], grid=False)  # `dose` is the only setting with more than one value; nothing changes with it
    asked = {"a.png": ""}
    assert "does not drop a figure on a model's word" in cp._check_figures({"a.png": {"drop": True, "why": "w"}}, asked, held)[0]
    problems = cp._check_figures({"a.png": {"shows": ["algae_peak"], "x": "dose", "panels": 1}}, asked, held)
    assert len(problems) == 1 and "the study records no number for each value of `dose`" in problems[0]
    assert "use as `x` one of the numbers every trial returns (algae_peak, bloom), with `series`: null" in problems[0]
    assert "`drop`" not in problems[0]
    # The way it names is accepted: one number against another, each trial's pair.
    pair = {"shows": ["algae_peak"], "x": "bloom", "series": None, "panels": 1}
    assert cp._check_figures({"a.png": pair}, asked, held) == []


def test_a_figure_of_one_number_against_another_is_not_split_by_a_setting_every_run_goes_through() -> None:
    """FI's own figure draws each trial's pair of numbers; with one pair per run it has nothing to split by such a setting
    (on a stored study's record it drew no figure). A figure drawn along another setting takes it as its lines, as before."""
    held = _inside_design(["nutrient"])
    asked = {"a.png": ""}
    pair = {"shows": ["algae_peak"], "x": "bloom", "series": "dose", "panels": 1}
    problems = cp._check_figures({"a.png": pair}, asked, held)
    assert len(problems) == 1 and "`series` is `dose`, which every run goes through together" in problems[0]
    assert "`algae_peak`, `bloom`" in problems[0] and "answer `series`: null, or one of nutrient" in problems[0]
    assert cp._check_figures({"a.png": {**pair, "series": None}}, asked, held) == []
    assert cp._check_figures({"a.png": {**pair, "series": "nutrient"}}, asked, held) == []
    assert cp._check_figures({"a.png": {**pair, "x": "nutrient"}}, asked, held) == []
    # Numbers the plan declares to change with it are recorded for each value: the split is accepted.
    both = _inside_design(["nutrient", "dose"])
    both["protocol"]["metrics"][1]["depends_on"] = ["nutrient", "dose"]
    assert cp._check_figures({"a.png": pair}, asked, both) == []
    # One of the pair recorded once per run is enough to have nothing to split: the one on `x`, or the one shown.
    half = _inside_design(["nutrient", "dose"])  # `algae_peak` for each value of `dose`, `bloom` once per run
    for answer in (pair, {**pair, "shows": ["bloom"], "x": "algae_peak"}):
        problems = cp._check_figures({"a.png": answer}, asked, half)
        assert len(problems) == 1 and "does not declare that `bloom` changes with it" in problems[0]
        assert "`algae_peak`" not in problems[0]


def test_a_number_the_plan_only_names_is_drawn_along_such_a_setting_only_when_the_record_holds_one_for_each_value() -> None:
    """FI works a named number out from its record of the trials when a figure shows it. The request and the check say the
    same: with a number recorded for each value it may be shown along the setting, with none it may not."""
    asked = {"a.png": ""}
    row = {"shows": ["bloom_days"], "x": "dose", "panels": 1}
    none = _inside_design(["nutrient"])
    none["protocol"]["named_results"] = json.loads(json.dumps(NAMED))
    problems = cp._check_figures({"a.png": row}, asked, none)
    assert len(problems) == 1 and "`bloom_days` would be worked out from a record that holds no number for each value of `dose`" in problems[0]
    assert "not an `x`" in cp._settings_said(none, ["dose", "nutrient"])
    assert cp._check_figures({"a.png": {**row, "x": "nutrient"}}, asked, none) == []
    some = _inside_design(["nutrient", "dose"])
    some["protocol"]["named_results"] = json.loads(json.dumps(NAMED))
    assert cp._check_figures({"a.png": row}, asked, some) == []
    assert "as `x` only for algae_peak, bloom_days, peak_ratio)" in cp._settings_said(some, ["dose", "nutrient"])
    # Beside a declared number that is one per run, each is said in its own words.
    both = cp._check_figures({"a.png": {**row, "shows": ["algae_peak", "bloom_days"]}}, asked, none)
    assert len(both) == 1 and "does not declare that `algae_peak` changes with it" in both[0] and "`bloom_days` would be" in both[0]


def test_the_way_forward_of_a_refused_figure_is_an_answer_the_check_accepts() -> None:
    held = _inside_design(["nutrient"])
    asked = {"a.png": ""}
    row = {"shows": ["algae_peak"], "x": "dose", "series": "nutrient", "panels": 1}
    problems = cp._check_figures({"a.png": row}, asked, held)
    assert len(problems) == 1
    assert "draw it along nutrient (its `series` is then another setting, which `dose` can be, or null)" in problems[0]
    assert cp._check_figures({"a.png": {**row, "x": "nutrient", "series": "dose"}}, asked, held) == []
    assert cp._check_figures({"a.png": {**row, "x": "nutrient", "series": None}}, asked, held) == []
    # Two settings every run goes through together: the figure is sent to the one its number is recorded for each value of.
    two = _inside_design(["shade"], grid=False)
    two["protocol"]["in_each_run"]["shade"] = ["sun", "dark"]
    along = {"shows": ["algae_peak", "algae_peak"], "x": "dose", "panels": 1}
    problems = cp._check_figures({"a.png": along}, asked, two)
    assert len(problems) == 1 and "draw it along shade" in problems[0] and problems[0].count("`algae_peak`") == 1
    assert cp._check_figures({"a.png": {**along, "x": "shade"}}, asked, two) == []


def test_a_search_plan_writes_such_a_setting_inside_its_search_block_and_is_held_to_the_same() -> None:
    """The plan that failed was a search: what every evaluation goes through together is under `protocol.optimisation`."""
    design = _inside_design([], grid=False)
    design["protocol"]["optimisation"] = {"in_each_run": design["protocol"].pop("in_each_run")}
    assert cp._per_value(design) == {"dose": []}
    problems = cp._check_figures({"a.png": {"shows": ["algae_peak"], "x": "dose", "panels": 1}}, {"a.png": ""}, design)
    assert len(problems) == 1 and "`x` is `dose`, which every run goes through together" in problems[0]
    assert "use as `x` one of the numbers every trial returns (algae_peak, bloom)" in problems[0]


def test_the_figures_request_says_what_can_be_drawn_along_a_setting_every_run_goes_through() -> None:
    said = cp._settings_said(_inside_design(["nutrient", "dose"]), ["dose", "nutrient"])
    assert said == "dose (every run goes through its values together: as `x` only for algae_peak), nutrient"
    none = cp._settings_said(_inside_design(["nutrient"]), ["dose", "nutrient"])
    assert ("dose (every run goes through its values together and no number is recorded for each of them: not an `x`, and a "
            "`series` only when `x` is another setting)") in none
    prompt = cp._figures_prompt(TEMPLATES, _inside_design(["nutrient"]), {"a.png": "a.png"}, [], "")
    assert "only when `x` is another setting), nutrient" in prompt


@pytest.mark.asyncio
async def test_a_figure_drawn_along_a_setting_every_run_goes_through_is_sent_back_and_the_second_answer_kept() -> None:
    design = _inside_design(["nutrient"])
    roles = {"results": {"algae_peak": {"role": "result", "depends_on": ["nutrient"], "returned": "each_run"},
                         "bloom": {"role": "result", "depends_on": ["nutrient"], "returned": "each_run"}}}
    names = [f.split(" ")[0] for f in PLANNED]
    first = {"figures": {n: {"shows": ["algae_peak"], "x": "dose", "series": None, "panels": 1} for n in names}}
    second = {"figures": {n: {"shows": ["algae_peak"], "x": "nutrient", "series": "dose", "panels": 1} for n in names}}
    fake = Fake(roles=[roles], comparisons=[{"comparisons": []}], figures=[first, second])
    out = await run(fake, design)
    assert fake.asked("figures") == 2 and "which every run goes through together" in fake.prompts[-1][1]
    c = contract.from_design(out.design, fi_analysis=True)
    assert [(f.x, f.series, f.declared) for f in c.figures] == [("nutrient", "dose", True)] * 3
