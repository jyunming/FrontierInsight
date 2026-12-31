"""The points a commission asks a study to show are read against the first draft, and what it leaves out is added from the
record (``Engine._add_what_was_asked``, ``core/asked_points.py``). Before, a point the record answers (which result is new, a
limit's second unit, a background theme) was left out of the paper and nothing said so. The model is a fake here."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core import asked_points as A

DRAFT = ("# Fins\n\n## Introduction\nFins cool a sink {{cite:1}}. We test two shapes.\n\n## Results\n"
         "The round fin keeps the sink at {{v:temp @ shape=round}} degrees. The flat fin is warmer.\n\n"
         "| shape | temp |\n|---|---|\n| round | 41 |\n\n## References\n1. A. Author. Fins. 2020. The flat fin is warmer.\n")
DATA = {"scope": "Two shapes.", "success": [{"condition": "The temperature of each shape", "verify": "a table"},
                                            {"condition": "Say which result is new", "verify": "one sentence"}]}


def test_what_would_count_against_the_study_is_a_point_too():
    got = A.points({**DATA, "failure": [{"condition": "a finer mesh moves the result", "verify": "the mesh check"}]})
    assert got[:2] == A.points(DATA) and got[2] == A.AGAINST + "a finer mesh moves the result (checked by: the mesh check)"


def _end() -> int:
    return DRAFT.index("## References")


def test_an_addition_goes_right_after_its_sentence_and_changes_nothing_else():
    text, used, refused = A.put_in(DRAFT, _end(), [
        {"point": 2, "after": "The flat fin is warmer.", "add": "This result is new; [1] tests round fins only."},
        {"point": 1, "after": "We test two shapes.", "add": "| a | b |\n|---|---|\n| 1 | 2 |"}])
    assert not refused and len(used) == 2
    assert "The flat fin is warmer. This result is new; [1] tests round fins only.\n\n| shape" in text
    assert "We test two shapes.\n\n| a | b |" in text
    assert text.replace(" This result is new; [1] tests round fins only.", "").replace("\n\n| a | b |\n|---|---|\n| 1 | 2 |", "") == DRAFT


@pytest.mark.parametrize("after,add,why", [
    ("Not in the draft.", "Text.", "exactly once"),
    ("Fins cool", "Text.", "inside a sentence"),
    ("| round | 41 |", "Text.", "heading or a table"),
    ("The flat fin is warmer.", "## New section\nText.", "heading, a figure"),
    ("The flat fin is warmer.", "![x](figures/a.png)", "heading, a figure"),
    ("The flat fin is warmer.", "See {{results_table}}.", "places itself"),
])
def test_an_addition_that_does_not_fit_is_left_out_and_said(after, add, why):
    text, used, refused = A.put_in(DRAFT, _end(), [{"point": 1, "after": after, "add": add}])
    assert text == DRAFT and not used and why in refused[0]["why"]


def test_a_sentence_copied_without_its_stop_is_found_and_keys_are_allowed():
    text, used, _ = A.put_in(DRAFT, _end(), [{"after": "The flat fin is warmer", "add": "It reads {{v:temp @ shape=flat}} {{cite:1}}."}])
    assert used and "The flat fin is warmer. It reads {{v:temp @ shape=flat}} {{cite:1}}.\n" in text


def test_the_readers_reply_is_read_or_refused():
    assert A.parse_missing('```json\n[{"point": 1, "missing": []}, {"point": "2", "missing": ["new or not"]}, '
                           '{"point": 9, "missing": ["x"]}]\n```', 2) == ([(2, "new or not")], True)
    assert A.parse_missing("I could not find anything missing.", 2) is None
    assert A.parse_missing("[1, 2]", 2) is None
    assert A.parse_missing('[{"point": 1, "missing": []}]', 2) == ([], False)  # nothing said of point 2
    assert A.parse_additions("no") is None
    assert A.parse_additions('[{"after": "a", "add": "b"}]') == ([{"after": "a", "add": "b"}], [])


def _engine(tmp_path: Path, replies: list[Any], data: dict[str, Any] | None = DATA):
    from tests.test_plan_optimisation import _engine as make

    eng = make(tmp_path, [])
    (eng.quest_root / ".fi").mkdir(parents=True, exist_ok=True)
    eng._commissioned = lambda: data is not None  # type: ignore[method-assign]
    eng._commission_data = lambda: data  # type: ignore[method-assign]
    asked: list[tuple[str, str]] = []

    async def chat(prompt: str, *, node: str | None = None, **_kw: Any) -> str:
        asked.append((node or "", prompt))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    eng._chat = chat  # type: ignore[method-assign]
    return eng, asked


STATE = {"topic": "Which fin is cooler?", "literature": [], "result_json": {}, "analysis": {}}
MISSING = json.dumps([{"point": 1, "missing": ["the flat fin's temperature"]}, {"point": 2, "missing": ["which result is new"]}])
NONE = json.dumps([{"point": 1, "missing": []}, {"point": 2, "missing": []}])
ADDED = json.dumps({"edits": [{"point": 2, "after": "The flat fin is warmer.", "add": "This result is new."}],
                    "not_added": [{"point": 1, "part": "the flat fin's temperature", "why": "The record has no such value."}]})


async def test_what_the_draft_leaves_out_is_added_and_the_rest_is_listed(tmp_path):
    from core import quality_report as Q

    eng, asked = _engine(tmp_path, [MISSING, NONE, ADDED])
    text = await eng._add_what_was_asked(dict(STATE), DRAFT)
    assert text == DRAFT.replace("The flat fin is warmer.\n\n|", "The flat fin is warmer. This result is new.\n\n|")
    assert [n for n, _ in asked] == ["write.asked", "write.asked", "write.add"]
    assert "2. Say which result is new (checked by: one sentence)" in asked[0][1]
    assert "Fins cool a sink [1]." in asked[0][1] and "Fins cool a sink {{cite:1}}." in asked[2][1]
    assert asked[2][1].count("- point 2: which result is new") == 1
    assert A.left_out(eng.quest_root)[0]["why"] == "The record has no such value."
    rows = Q._asked_point_problems(SimpleNamespace(root=eng.quest_root))
    assert rows[0]["stage"] in Q.STAGES and "the flat fin's temperature" in str(rows[0])


@pytest.mark.parametrize("replies,calls,said", [
    ([NONE, NONE], 2, ""),
    (["what?", "what?"], 2, ""),
    (['[{"point": 1, "missing": []}]', "what?"], 2, ""),
    (['[{"point": 1, "missing": ["a unit"]}]', NONE, "what?"], 3, "a unit"),
    ([MISSING, MISSING, "what?"], 3, "could not be read"),
    ([RuntimeError("down"), RuntimeError("down")], 2, ""),
    ([MISSING, RuntimeError("down"), RuntimeError("down")], 3, "failed"),
    ([MISSING, NONE, ADDED.replace("The flat fin is warmer.", "Nowhere in the draft.")], 3, "which result is new"),
])
async def test_the_draft_stays_when_nothing_is_missing_or_a_call_fails(tmp_path, replies, calls, said):
    eng, asked = _engine(tmp_path, replies)
    A.write(eng.quest_root, {"not_added": [{"part": "of an earlier draft"}]})
    assert await eng._add_what_was_asked(dict(STATE), DRAFT) == DRAFT
    left = A.left_out(eng.quest_root)
    assert len(asked) == calls and "of an earlier draft" not in str(left)
    assert (said in str(left) and left) if said else left == []


def test_the_scope_is_a_point_and_the_plans_reasons_are_listed():
    assert A.scope_point({"scope": "Fins from 2 to 9 mm;\n say why these."}) == [A.SCOPE + "Fins from 2 to 9 mm; say why these."]
    assert A.scope_point({}) == A.scope_point({"scope": " "}) == A.scope_point({"scope": ["2 mm"]}) == []
    plan = {"simplifications": [{"id": "X1", "replaces": "every length from 2 to 9 mm", "because": "each takes\nan hour"},
                                {"id": "X2", "replaces": "radiation"}, "a word"], "precision": {"reason": "half a kelvin is seen"}}
    assert A.reasons(plan) == "- every length from 2 to 9 mm: each takes an hour\n- the precision aimed for: half a kelvin is seen"
    assert A.reasons(None) == A.reasons({"simplifications": "none", "precision": 0.1}) == "(none)"


async def test_the_reason_for_a_choice_the_scope_asks_for_is_told_from_the_plan(tmp_path):
    missing = json.dumps([{"point": 1, "missing": []}, {"point": 2, "missing": []}, {"point": 3, "missing": ["why these lengths"]}])
    added = json.dumps({"edits": [{"point": 3, "after": "The flat fin is warmer.", "add": "Three lengths were run because each takes an hour."}]})
    eng, asked = _engine(tmp_path, [missing, NONE, added], {**DATA, "scope": "Fins from 2 to 9 mm; the study says why it took these lengths."})
    eng._protocol_block = lambda state, **_kw: {"simplifications": [{"replaces": "every length from 2 to 9 mm", "because": "each takes an hour"}]}
    text = await eng._add_what_was_asked(dict(STATE), DRAFT)
    assert "The flat fin is warmer. Three lengths were run because each takes an hour." in text
    assert f"3. {A.SCOPE}Fins from 2 to 9 mm; the study says why it took these lengths." in asked[0][1]
    assert "- every length from 2 to 9 mm: each takes an hour" in asked[2][1] and "- point 3: why these lengths" in asked[2][1]


async def test_a_study_without_a_commission_is_not_asked(tmp_path):
    eng, asked = _engine(tmp_path, [], data=None)
    assert await eng._add_what_was_asked(dict(STATE), DRAFT) == DRAFT and not asked


FIGURE = '![**Figure {n}.** Temperature against flow ("round", left).](figures/{f}.png)'


def test_a_figure_no_sentence_names_is_missing_from_the_draft():
    seen = "Figures 1 and 3 show the fins.\n\n" + "\n\n".join(FIGURE.format(n=n, f=f"f{n}") for n in (1, 2, 3)) + "\n\nSee [4], Figure 2 there.\n"
    parts = A.unnamed_figures(seen.replace("See [4], Figure 2 there.", ""))
    assert len(parts) == 1 and "Figure 2" in parts[0] and 'Temperature against flow ("round", left).' in parts[0]
    assert A.unnamed_figures(seen.replace("Figures 1 and 3", "Figures 1 to 3")) == []


@pytest.mark.parametrize("data,replies,nodes", [
    (DATA, [NONE, NONE, ADDED], ["write.asked", "write.asked", "write.add"]),
    (DATA, ["what?", "what?", ADDED], ["write.asked", "write.asked", "write.add"]),
    (None, [ADDED], ["write.add"]),
])
async def test_a_sentence_is_asked_for_a_figure_nothing_names(tmp_path, monkeypatch, data, replies, nodes):
    from core import engine_write

    monkeypatch.setattr(engine_write, "_place_figures", lambda text, *_a, **_k: (text + "\n" + FIGURE.format(n=1, f="a") + "\n", ["a.png"], 0))
    eng, asked = _engine(tmp_path, replies, data)
    text = await eng._add_what_was_asked(dict(STATE), DRAFT)
    assert "The flat fin is warmer. This result is new." in text and [n for n, _ in asked] == nodes
    assert A.FIGURES in asked[-1][1] and "a sentence that names Figure 1" in asked[-1][1]
    assert all(A.FIGURES not in prompt for node, prompt in asked if node == "write.asked")


async def test_the_supplements_tables_are_told_and_no_table_goes_past_what_a_paper_shows(tmp_path, monkeypatch):
    """One step put five tables into a paper whose supplement held them all: the reader was never told of the supplement."""
    from core import asked_results as R

    table = {"point": 1, "after": "The flat fin is warmer.", "add": "The values are:\n\n| shape | temp |\n|---|---|\n| flat | 52 |"}
    reply = json.dumps({"edits": [table], "not_added": []})
    for room, put in ((1, True), (0, False)):
        monkeypatch.setattr(R, "MAX_BODY", 1 + room)  # the draft has one table
        eng, asked = _engine(tmp_path / str(room), [MISSING, NONE, reply])
        monkeypatch.setattr(eng, "_write_asked_results", lambda _state: None)  # it would write the file from this study's (no) records
        (eng.quest_root / R.MORE_FILE).write_text("**Table S1.** Yield at each speed.\n\n| speed | yield |\n|---|---|\n| 1 | 2 |\n", encoding="utf-8")
        text = await eng._add_what_was_asked(dict(STATE), DRAFT)
        assert ("| flat | 52 |" in text) is put
        assert put or "as many tables" in str(A.left_out(eng.quest_root))
        assert ("The paper has room for one more table:" if room else "The paper has room for no more table:") in asked[-1][1]
        assert all("- **Table S1.** Yield at each speed. Columns: speed | yield. 1 rows, for 1" in p for _n, p in asked)


def test_the_supplements_tables_are_listed_by_title_and_columns():
    assert A.supplement_tables("") == "(none)" and A.tables_in(DRAFT) == 1
