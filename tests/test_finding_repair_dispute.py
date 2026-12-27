"""One earlier finding's test fails on a repair that passes every other check (core/finding_repair.py ``_settle_dispute``):
the model is asked which of the two tests states the plan; only "the new one" lets the repair through and drops the earlier
test as a guard. Neutral code (a mass on a damped spring)."""
from __future__ import annotations

import asyncio
import copy
import string
from pathlib import Path
from typing import Any

import pytest

from core import finding_repair as fr
from tests.test_finding_repair import FAILING, GOOD, Run, _block

AGENTS = Path(__file__).parent.parent / "agents"
SECOND = "import spring\n\ndef test_q2():\n    assert spring.quality(2, 3, 2) == 4.0, 'the offset is one'\n"
SECOND_FIX = "def quality(m, w, c):\n    return m * w / c + 1.0\n"
ITEMS = [{"id": "F-a", "function": "quality"}, {"id": "F-b", "function": "quality"}]


def _answer(says: str, reason: str = "the earlier test states a stand-in", breaks: str = "") -> str:
    return f'Reading both.\n{{"states_the_plan": "{says}", "reason": "{reason}", "repair_breaks_plan": "{breaks}"}}'


def _run(tmp_path: Path, dispute: list[str], *, repairs: list[str] | None = None, with_prompt: bool = True,
         other: str = "") -> Run:
    # the question goes to the reading model when the study has one, else to the code model
    run = Run(tmp_path, ITEMS, {"code:test": [_block(FAILING), _block(SECOND)],
                                "code:repair": repairs or [_block(GOOD), _block(SECOND_FIX)],
                                ("other:dispute" if other else "code:dispute"): dispute}, other=other)
    if with_prompt:
        run.env.prompts["code_finding_dispute"] = string.Template((AGENTS / "code_finding_dispute.md").read_text(encoding="utf-8"))
    return run


def test_the_new_test_stating_the_plan_lets_the_repair_through_and_drops_the_earlier_test(tmp_path: Path) -> None:
    run = _run(tmp_path, [_answer("new")])
    seen: list[dict[str, Any]] = []
    plain = run._ask

    async def ask(prompt: str, who: str, kind: str) -> str:
        if kind == "dispute":  # what is on disk (the record) at the moment of the request
            b = run.record["issues"]["F-b"]
            seen.append({"n": b["calls"]["dispute"], "total": run.record["finding_calls"], "memo": copy.deepcopy(b["disputes"]),
                         "head": prompt.startswith(fr.DISPUTE_HEAD), "both": "assert spring.quality(2, 3, 2) == 3.5" in prompt
                         and "== 4.0" in prompt and "+ 1.0" in prompt})
        return await plain(prompt, who, kind)

    run.env.ask = ask
    assert run.go() == ["spring.py"]
    a, b = run.record["issues"]["F-a"], run.record["issues"]["F-b"]
    assert b["outcome"] == "fixed" and "+ 1.0" in (run.code / "spring.py").read_text(encoding="utf-8")
    assert len(seen) == 1 and seen[0]["n"] == 1 and seen[0]["total"] >= 5 and seen[0]["head"] and seen[0]["both"]
    assert next(iter(seen[0]["memo"].values())) == {"asked": True, "model": "writer"}, "counted and marked before the request"
    assert run.record["accepted_tests"] == [b["test"]]
    assert (run.root / a["test"]).is_file(), "the test file stays on disk"
    [dropped] = run.record["dropped_tests"]
    assert dropped["test"] == a["test"] and dropped["finding"] == "F-b" and dropped["by"] == "writer" and "stand-in" in dropped["reason"]
    assert b["repairs"][-1]["dropped_tests"] == [a["test"]]
    [entry] = b["disputes"].values()
    [key] = b["disputes"]
    assert key.startswith(a["test"] + "#") and entry["verdict"] == "new"


@pytest.mark.parametrize("says", ["earlier", "both", "neither", "garbage"])
def test_any_other_answer_refuses_as_before_and_the_question_is_asked_once(tmp_path: Path, says: str) -> None:
    run = _run(tmp_path, [_answer(says), _answer("new")], repairs=[_block(GOOD)] + [_block(SECOND_FIX)] * 4)
    run.go()
    a, b = run.record["issues"]["F-a"], run.record["issues"]["F-b"]
    assert b["outcome"] != "fixed" and run.record["accepted_tests"] == [a["test"]]
    assert all(r["why"].startswith("it broke checks that passed before: finding:") for r in b["repairs"])
    assert [k for _w, k, _n in run.asked].count("dispute") == 1, "the same repair again reads the answer kept, never the model"
    assert b["calls"]["dispute"] == 1 and "dropped_tests" not in run.record


def test_another_repair_is_asked_about_on_its_own_even_after_an_earlier_one_was_refused(tmp_path: Path) -> None:
    run = _run(tmp_path, [_answer("earlier"), _answer("new")],
               repairs=[_block(GOOD), _block(SECOND_FIX), _block(SECOND_FIX.replace("m * w / c + 1.0", "1.0 + m * w / c"))])
    run.go()
    a, b = run.record["issues"]["F-a"], run.record["issues"]["F-b"]
    assert b["outcome"] == "fixed" and b["calls"]["dispute"] == 2 and len(b["disputes"]) == 2
    assert [d["verdict"] for d in b["disputes"].values()] == ["earlier", "new"]
    assert run.record["accepted_tests"] == [b["test"]] and [d["test"] for d in run.record["dropped_tests"]] == [a["test"]]


def test_without_the_request_the_earlier_test_still_refuses(tmp_path: Path) -> None:
    run = _run(tmp_path, [_answer("new")], with_prompt=False)
    run.go()
    assert run.record["issues"]["F-b"]["outcome"] != "fixed" and "dispute" not in [k for _w, k, _n in run.asked]


def test_a_question_already_asked_is_never_asked_again_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fr, "_dispute_key", lambda test, edits: test + "#same")
    run = _run(tmp_path, [_answer("new")])
    run.record["issues"]["F-b"]["disputes"] = {".fi/finding_tests/F-a_1.py#same": {"asked": True, "model": "writer"}}
    run.go()
    assert run.record["issues"]["F-b"]["outcome"] != "fixed" and "dispute" not in [k for _w, k, _n in run.asked]


def test_a_repair_that_fails_another_check_is_never_asked_about(tmp_path: Path) -> None:
    run = _run(tmp_path, [_answer("new")])

    def static() -> dict[str, int]:  # the repair of F-b, and only it, adds a fault to a static check
        return {"grid_keys": 1 if "+ 1.0" in (run.code / "spring.py").read_text(encoding="utf-8") else 0}

    run.env.static = static
    run.go()
    assert run.record["issues"]["F-b"]["outcome"] != "fixed" and "dispute" not in [k for _w, k, _n in run.asked]


def test_a_request_that_cannot_be_made_is_given_back_and_the_repair_is_refused(tmp_path: Path) -> None:
    run = _run(tmp_path, [])
    plain = run._ask

    async def ask(prompt: str, who: str, kind: str) -> str:
        if kind == "dispute":
            raise RuntimeError("provider down")
        return await plain(prompt, who, kind)

    run.env.ask = ask
    run.go()
    b = run.record["issues"]["F-b"]
    assert b["outcome"] != "fixed" and b["calls"].get("dispute", 0) == 0 and not b.get("disputes")
    assert any("could not be asked" in r["why"] for r in b["repairs"])


def test_the_quests_request_limit_is_kept(tmp_path: Path) -> None:
    from core import code_review as review

    run = _run(tmp_path, [_answer("new")])
    plain = run._ask

    async def ask(prompt: str, who: str, kind: str) -> str:
        if kind == "repair" and "+ 1.0" not in (run.code / "spring.py").read_text(encoding="utf-8"):
            run.record["finding_calls"] = review.MAX_FINDING_CALLS - 1  # the repair's own request takes the last one
        return await plain(prompt, who, kind)

    run.env.ask = ask
    run.go()
    assert run.record["issues"]["F-b"]["outcome"] != "fixed" and "dispute" not in [k for _w, k, _n in run.asked]


def test_a_repair_for_the_rerun_asks_nothing_and_drops_nothing(tmp_path: Path) -> None:
    run = _run(tmp_path, [_answer("earlier")], repairs=[_block(GOOD)] + [_block(SECOND_FIX)] * 3)
    run.go()  # the earlier test is kept: the baseline holds it as passing
    b = run.record["issues"]["F-b"]
    asked = [k for _w, k, _n in run.asked].count("dispute")
    run.replies["code:repair"] = [_block(SECOND_FIX)]
    run.record["issues"]["F-b"]["disputes"] = {}
    run.env.baseline = {}  # as the engine's rerun environment: no earlier test is kept as a guard there
    got = asyncio.run(fr.repair_for_rerun(run.env, b, "spring.py"))
    assert [k for _w, k, _n in run.asked].count("dispute") == asked, "nothing of the quest changes: no question"
    assert run.record["issues"]["F-a"]["test"] in run.record["accepted_tests"] and "dropped_tests" not in run.record
    assert got and not run.record["issues"]["F-b"]["disputes"]


def test_with_two_models_the_reading_model_is_asked_not_the_one_that_wrote_the_repair(tmp_path: Path) -> None:
    run = _run(tmp_path, [_answer("new")], other="reader")
    run.go()
    b = run.record["issues"]["F-b"]
    assert [w for w, k, _n in run.asked if k == "dispute"] == ["other"]
    assert b["outcome"] == "fixed" and [e["model"] for e in b["disputes"].values()] == ["reader"]
    assert run.record["dropped_tests"][0]["by"] == "reader"


def test_with_one_model_that_one_is_asked(tmp_path: Path) -> None:
    run = _run(tmp_path, [_answer("new")])
    run.go()
    assert [w for w, k, _n in run.asked if k == "dispute"] == ["code"]
    assert run.record["dropped_tests"][0]["by"] == "writer"


@pytest.mark.parametrize("reply", ["", "no json here", '{"states_the_plan": 3}', '{"states_the_plan": "new", "reason": "r"}',
                                   '{"states_the_plan": "new", "reason": "r", "repair_breaks_plan": 4}'])
def test_a_reply_that_cannot_be_read_stays_a_refusal(tmp_path: Path, reply: str) -> None:
    run = _run(tmp_path, [reply], repairs=[_block(GOOD)] + [_block(SECOND_FIX)] * 4, other="reader")
    run.go()
    b = run.record["issues"]["F-b"]
    assert b["outcome"] != "fixed" and "dropped_tests" not in run.record
    assert [e["verdict"] for e in b["disputes"].values()] == ["none"]


PLAN = """# Plan: a damped spring

## Checks already made

- Found (high): E9: quality is wrong, the offset of quality is missing. Fix: add the offset to quality.
- The checks were read by a second model; quality was changed in version 3.

## The design (used as written)

```yaml
hypothesis: the quality of a spring grows with the mass
method: the quality is the mass times the weight over the count plus an offset of one half
protocol:
  model:
    summary: a mass on a damped spring
    equations:
    - id: E1
      formula: q = m * w / c + 0.5
      example:
        inputs:
          m: 2
        expected_formula: 3.5
```
"""


def _with_plan(tmp_path: Path, dispute: list[str], **kw: Any) -> Run:
    run = _run(tmp_path, dispute, **kw)
    (run.root / "plan.md").write_text(PLAN, encoding="utf-8")
    return run


def test_a_line_of_the_review_log_never_reaches_the_question_only_the_designs_own_words_do(tmp_path: Path) -> None:
    run = _with_plan(tmp_path, [_answer("new")])
    run.go()
    [prompt] = [p for p in run.prompts if p.startswith(fr.DISPUTE_HEAD)]
    plan = prompt.split("# The earlier finding")[0]
    assert "plus an offset of one half" in plan and "q = m * w / c + 0.5" in plan and "a mass on a damped spring" in plan
    assert "Found (high)" not in prompt and "read by a second model" not in prompt and "Checks already made" not in prompt
    assert "expected_formula" not in plan, "an equation's worked example is not shown"


def test_a_repair_that_does_something_the_plan_rules_out_is_refused_with_its_line(tmp_path: Path) -> None:
    run = _with_plan(tmp_path, [_answer("new", breaks="the quality is the mass times the weight over the count plus an offset of one half")],
                     repairs=[_block(GOOD)] + [_block(SECOND_FIX)] * 4)
    run.go()
    b = run.record["issues"]["F-b"]
    assert b["outcome"] != "fixed" and "dropped_tests" not in run.record
    [entry] = b["disputes"].values()
    assert entry["verdict"] == "new" and entry["breaks_found"] is True and entry["let_through"] is False
    assert any("rules out: the quality is the mass" in r["why"] for r in b["repairs"])


def test_a_quoted_line_that_is_not_in_the_plan_is_not_accepted_either(tmp_path: Path) -> None:
    run = _with_plan(tmp_path, [_answer("new", breaks="the spring never moves")], repairs=[_block(GOOD)] + [_block(SECOND_FIX)] * 4)
    run.go()
    b = run.record["issues"]["F-b"]
    assert b["outcome"] != "fixed" and "dropped_tests" not in run.record
    [entry] = b["disputes"].values()
    assert entry["breaks_found"] is False and any("not in the plan" in r["why"] for r in b["repairs"])


def test_a_quoted_line_is_found_whatever_the_whitespace() -> None:
    assert fr._in_plan("a  mass\non   a spring", "x\na mass on a\n  spring y") and not fr._in_plan("a mass", "the mass") and not fr._in_plan("", "x")


def test_a_plan_too_long_to_show_whole_is_never_cut_and_the_question_is_not_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fr, "DISPUTE_PLAN_LIMIT", 50)
    run = _with_plan(tmp_path, [_answer("new")])
    run.go()
    assert run.record["issues"]["F-b"]["outcome"] != "fixed" and "dispute" not in [k for _w, k, _n in run.asked]
    assert fr._plan_text(run.env) is None


def test_a_study_without_a_plan_record_shows_the_equations_the_reader_was_given(tmp_path: Path) -> None:
    run = _run(tmp_path, [_answer("new")])
    run.env.equations = '[{"id": "E1", "formula": "q = m"}]'
    run.go()
    [prompt] = [p for p in run.prompts if p.startswith(fr.DISPUTE_HEAD)]
    assert '"formula": "q = m"' in prompt


def test_the_question_keeps_the_plans_numbers_and_the_reason_loses_them_before_the_code_writer_reads_it(tmp_path: Path) -> None:
    run = _with_plan(tmp_path, [_answer("earlier", reason="the check expects 3.5")])
    run.env.scrub = lambda text: text.replace("3.5", "[hidden]")
    text = fr._plan_text(run.env)
    asked: list[str] = []
    plain = run._ask

    async def ask(prompt: str, who: str, kind: str) -> str:
        if kind == "dispute":
            asked.append(prompt)
        return await plain(prompt, who, kind)

    run.env.ask = ask
    run.go()
    assert asked and text and text in asked[0] and "[hidden]" not in asked[0]
    [entry] = run.record["issues"]["F-b"]["disputes"].values()
    assert entry["reason"] == "the check expects [hidden]"


def test_a_change_too_long_to_show_whole_is_never_cut_and_the_question_is_not_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fr, "DISPUTE_PART_LIMIT", 40)
    run = _with_plan(tmp_path, [_answer("new")])
    run.go()
    assert run.record["issues"]["F-b"]["outcome"] != "fixed" and "dispute" not in [k for _w, k, _n in run.asked]
