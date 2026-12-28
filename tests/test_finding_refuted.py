"""A repair that does what a finding asks breaks a known-answer check that the code as it is meets (core/finding_repair.py
``_refuted``): the reading model is asked once what is wrong, and only the answer that the finding is wrong ends it. Neutral
code (a mass on a damped spring)."""
from __future__ import annotations

import json
import string
from pathlib import Path
from typing import Any

import pytest

from core import code_findings, code_review, frozen_protocol, quality_report
from core import finding_repair as fr
from tests.test_finding_repair import FAILING, GOOD, SOURCE, Run, _block
from tests.test_finding_repair_behaviour import KEEPS, _answers

AGENTS = Path(__file__).parent.parent / "agents"
CHECK = {"name": "unit_quality", "kind": "special_case", "check": "all inputs one", "case": {"m": 1, "w": 1, "c": 1},
         "measure": "quality", "expected": 1.0, "tolerance": 1e-6}


def _says(wrong: str, reason: str = "the offset is undone where the quality is reported") -> str:
    return f'The check runs the code.\n{{"wrong": "{wrong}", "reason": "{reason}"}}'


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: list[str], repairs: list[str], other: str = "reader") -> Run:
    who = "other" if other else "code"
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(r) for r in repairs],
                                          f"{who}:dispute": answers}, other=other)
    run.env.prompts["code_finding_refuted"] = string.Template((AGENTS / "code_finding_refuted.md").read_text(encoding="utf-8"))
    run.env.known_answers = _answers(run, [])
    monkeypatch.setattr(frozen_protocol, "protocol_of", lambda _root: {"grid": {"m": [1, 2]}, "oracles": [CHECK]})
    return run


def _asked(run: Run) -> list[str]:
    return [w for w, k, _n in run.asked if k == "dispute"]


def test_a_finding_the_reading_model_calls_wrong_ends_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path, monkeypatch, [_says("finding")], [GOOD] * 4)
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["demonstrated"] is False and issue["outcome"] == code_findings.NOT_DEMONSTRATED
    assert issue["refuted_by"] == ["unit_quality"] and "undone" in issue["reason"]
    assert issue["refute"]["checks"] == {"unit_quality": [1.0, 1.5]} and issue["refute"]["model"] == "reader"
    assert len(issue["repairs"]) == 1, "no more repairs of what is not a fault"
    assert code_findings.shown_open(run.record) == [] and code_findings.changing_open(run.record) == []
    assert code_findings.summary(run.record)["open_result_changing_demonstrated"] == 0
    assert (run.code / "spring.py").read_text(encoding="utf-8") == SOURCE
    [question] = [p for p in run.prompts if p.startswith("# A Finding That")]
    assert "measured on the code as it is: 1.0" in question and "measured after the repair: 1.5" in question
    assert "+    return m * w / c + 0.5" in question and "'the factor is wrong'" in question
    text = "\n".join(quality_report._issue_lines({"issues": quality_report._issue_rows(run.record), "issue_summary": {}}))
    assert "broke a known-answer check the code meets, and the model that reads the code judged it" in text and "could be written" not in text


@pytest.mark.parametrize("wrong", ["repair", "check", "cannot tell", "garbage"])
def test_any_other_answer_leaves_the_repairs_to_go_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: str) -> None:
    run = _run(tmp_path, monkeypatch, [_says(wrong), _says("finding")], [GOOD, GOOD, KEEPS])
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "fixed" and "refuted_by" not in issue and issue["refute"]["wrong"] == wrong
    assert _asked(run) == ["other"], "asked once per finding, whatever the next repair breaks"


def test_a_check_with_no_number_after_the_repair_is_no_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path, monkeypatch, [_says("finding")], [GOOD] * 4)
    plain = run.env.known_answers

    async def lost() -> dict[str, dict[str, Any]]:
        got = await plain()  # type: ignore[misc]
        return {n: a if a["passed"] else {"passed": None, "value": None} for n, a in got.items()}

    run.env.known_answers = lost
    run.go()
    assert _asked(run) == [] and run.record["issues"]["F-1"]["outcome"] == code_findings.GAVE_UP


def test_only_the_answer_itself_counts_not_an_object_inside_it() -> None:
    inner = '{"analysis": {"wrong": "finding", "reason": "one guess"}, "wrong": "repair", "reason": "it adds an offset"}'
    assert fr._last_answer("First {a guess}. " + inner, "wrong") == ("repair", "it adds an offset")


def test_a_model_that_cannot_be_used_leaves_the_question_to_be_asked_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path, monkeypatch, [_says("finding")], [GOOD] * 4)
    plain = run._ask

    async def ask(prompt: str, who: str, kind: str) -> str:
        if kind == "dispute":
            raise fr.ProviderUnusable("no sign-in")
        return await plain(prompt, who, kind)

    run.env.ask = ask
    with pytest.raises(fr.ProviderUnusable):
        run.go()
    issue = run.record["issues"]["F-1"]
    assert "refute" not in issue and issue["calls"]["refute"] == 0
    run.env.ask = plain
    run.go()
    assert issue["refuted_by"] == ["unit_quality"]


def test_the_question_shows_the_repair_as_fi_measured_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path, monkeypatch, [_says("finding")], [GOOD] * 4)
    place = fr._place

    def placed(env: Any, *a: Any) -> Any:
        got = place(env, *a)
        env.tried = {"spring.py": "UNITS = 'left out by FI'\n"}  # the reply as it came, before FI put a part of it back
        return got

    monkeypatch.setattr(fr, "_place", placed)
    run.go()
    [question] = [p for p in run.prompts if p.startswith("# A Finding That")]
    assert "left out by FI" not in question and "+    return m * w / c + 0.5" in question


@pytest.mark.parametrize("change", [
    lambda s: s.replace("return m * w / c\n", "return 1.0 * m * w / c\n"),  # the function itself
    lambda s: s.replace("import math\n", "import math\n\nSCALE = 2.0\n"),  # a number beside it
])
def test_a_refuted_finding_is_a_new_question_only_when_its_code_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                        change: Any) -> None:
    run = _run(tmp_path, monkeypatch, [_says("finding"), _says("repair")], [GOOD, KEEPS])
    run.go()
    issue = run.record["issues"]["F-1"]
    (run.code / "spring.py").write_text(SOURCE + "\n\ndef other():\n    return 1\n", encoding="utf-8")
    fr.reopen_changed(run.record, run.code)
    run.go()
    assert issue["refuted_by"] == ["unit_quality"] and len(_asked(run)) == 1, "another function changed: nothing new"
    assert "flagged and not shown" not in code_findings.convergence_line(run.record)
    (run.code / "spring.py").write_text(change(SOURCE), encoding="utf-8")
    fr.reopen_changed(run.record, run.code)
    run.replies["code:test"] = [_block(FAILING)]
    run.go()
    assert "refuted_by" not in issue and issue["outcome"] == "fixed"


@pytest.mark.parametrize("change, asked", [
    (lambda c: (c / "helper.py").write_text("def scaled(x):\n    return SCALE * x\n\n\nSCALE = 3.0\n", encoding="utf-8"), True),
    (lambda c: (c / "deeper.py").write_text("def offset():\n    return 9.0\n", encoding="utf-8"), True),
    (lambda c: (c / "report.py").write_text("def table():\n    return 'other'\n", encoding="utf-8"), False),
], ids=["a number of a helper's file", "a function the helper calls", "a file it never reaches"])
def test_the_code_a_refuted_finding_is_about_spans_files(tmp_path: Path, change: Any, asked: bool) -> None:
    for name, text in {"spring.py": "from helper import scaled\n\n\ndef quality(m):\n    return scaled(m)\n\n\nif __name__ == '__main__':\n    import report\n    print(report.table())\n",
                       "helper.py": "import deeper\n\nSCALE = 2.0\n\n\ndef scaled(x):\n    return SCALE * x + deeper.offset()\n",
                       "deeper.py": "def offset():\n    return 0.0\n", "report.py": "def table():\n    return 'one'\n"}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    issue = {"id": "F-1", "file": "spring.py", "function": "quality"}
    before = fr._judged_code(tmp_path, issue, "spring.py")
    change(tmp_path)
    assert (fr._judged_code(tmp_path, issue, "spring.py") != before) is asked


def test_the_code_of_a_finding_under_another_name_or_outside_functions(tmp_path: Path) -> None:
    (tmp_path / "study").mkdir()
    (tmp_path / "study" / "model.py").write_text("def compute(x):\n    return x\n", encoding="utf-8")
    (tmp_path / "simulate.py").write_text("from study.model import compute as run\n\n\ndef result(x):\n    return run(x)\n", encoding="utf-8")
    (tmp_path / "script.py").write_text("value = 1\nprint(value)\n", encoding="utf-8")
    (tmp_path / "notes.py").write_bytes("# coding: cp1252\n# caf\u00e9\n".encode("cp1252"))  # read as it is, never an error
    (tmp_path / "by_text.py").write_text("import study.model as m\n\n\ndef result(x):\n    return getattr(m, 'compute')(x)\n", encoding="utf-8")
    renamed = {"id": "F-1", "file": "simulate.py", "function": "result"}
    texts = [fr._judged_code(tmp_path, renamed, "by_text.py")]
    plain = {"id": "F-2", "file": "script.py", "function": ""}
    before = [fr._judged_code(tmp_path, renamed, "simulate.py"), fr._judged_code(tmp_path, plain, "script.py")]
    (tmp_path / "study" / "model.py").write_text("def compute(x):\n    return 2 * x\n", encoding="utf-8")
    (tmp_path / "script.py").write_text("value = 2\nprint(value)\n", encoding="utf-8")
    after = [fr._judged_code(tmp_path, renamed, "simulate.py"), fr._judged_code(tmp_path, plain, "script.py")]
    assert before[0] != after[0] and before[1] != after[1]
    assert fr._judged_code(tmp_path, renamed, "by_text.py") != texts[0]


def test_a_refuted_finding_is_not_told_as_open(tmp_path: Path) -> None:
    problem = {"fid": "F-1", "kind": "metric", "name": "quality", "status": "different", "text": "another offset"}
    record = {"problems": [problem], "issues": {"F-1": {"outcome": code_findings.NOT_DEMONSTRATED}}}
    assert code_review.still_open(record) == [problem]
    record["issues"]["F-1"]["refuted_by"] = ["unit_quality"]  # type: ignore[index]
    assert code_review.still_open(record) == []


def test_a_study_with_one_model_asks_that_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path, monkeypatch, [_says("finding")], [GOOD] * 4, other="")
    run.go()
    assert _asked(run) == ["code"] and run.record["issues"]["F-1"]["refuted_by"] == ["unit_quality"]


def test_a_request_that_could_not_be_made_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _run(tmp_path, monkeypatch, [], [GOOD, KEEPS])
    plain = run._ask

    async def ask(prompt: str, who: str, kind: str) -> str:
        if kind == "dispute":
            raise RuntimeError("the line is down")
        return await plain(prompt, who, kind)

    run.env.ask = ask
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "fixed" and "refute" not in issue and issue["calls"].get("refute", 0) == 0
    json.dumps(run.record)  # the record stays plain JSON
