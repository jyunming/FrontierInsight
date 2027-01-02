"""Test-first repair of one finding at a time (core/finding_repair.py), without the engine: the splice of a reply's functions
into a file, the harness that runs a finding's test, and the loop itself with a scripted model and an in-memory record.
Neutral code (a mass on a damped spring)."""
from __future__ import annotations

import asyncio
import json
import re
import string
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from core import code_findings as cf
from core import finding_repair as fr

SOURCE = '''import math


# E1
def quality(m, w, c):
    return m * w / c


def damping(m, k, c):
    return c / (2.0 * math.sqrt(m * k))


def helper(x):
    return x
'''


def _block(text: str) -> str:
    return f"```python\n{text}```"


def test_a_reply_replaces_the_functions_it_defines_and_nothing_else() -> None:
    new, names, why = fr.splice(SOURCE, _block("def quality(m, w, c):\n    return m * w / (c + 0.0)\n"))
    assert why == "" and names == ["quality"]
    assert "(c + 0.0)" in new and "# E1\ndef quality" in new, "the label above the function stays"
    assert new.split("def damping")[1] == SOURCE.split("def damping")[1], "the other functions are as they were"
    assert new.startswith("import math")


def test_a_function_keeps_its_parameters_and_a_reply_may_change_only_a_few_functions() -> None:
    new, _names, why = fr.splice(SOURCE, _block("def quality(m, c, w):\n    return 1\n"))
    assert new is None and "must keep its parameters (m, w, c)" in why
    many = "".join(f"def {n}(m, w, c):\n    return 1\n\n" for n in ("quality",)) + (
        "def damping(m, k, c):\n    return 1\n\ndef helper(x):\n    return 2\n\ndef quality2(a):\n    return 0\n")
    new, names, why = fr.splice(SOURCE, _block(many + "def damping2(x):\n    return 1\n"))
    assert new is not None and names == ["quality", "damping", "helper", "quality2", "damping2"][:len(names)]
    too_many = SOURCE + "def extra(a):\n    return a\n"
    reply = "".join(f"def {n}(*a):\n    return 1\n\n" for n in ())  # placeholder: built below from the file itself
    funcs = ["quality(m, w, c)", "damping(m, k, c)", "helper(x)", "extra(a)"]
    reply = "".join(f"def {f}:\n    return 1\n\n" for f in funcs)
    got, _n, why = fr.splice(too_many, _block(reply))
    assert got is None and "replaces 4 functions" in why


def test_new_helpers_and_imports_come_with_the_reply_and_a_reply_with_no_function_is_no_reply() -> None:
    reply = _block("import numpy as np\n\n\ndef quality(m, w, c):\n    return np.divide(m * w, c)\n\n\ndef _safe(x):\n    return x\n")
    new, names, why = fr.splice(SOURCE, reply)
    assert why == "" and names == ["quality", "_safe"] and "import numpy as np" in new and "def _safe" in new
    assert fr.splice(SOURCE, "no code here")[0] is None and fr.splice(SOURCE, _block("x = 1\n"))[0] is None
    assert fr.splice(SOURCE, _block("def quality(m, w, c:\n"))[0] is None
    assert fr.splice("def broken(:\n", _block("def a():\n    pass\n"))[0] is None


def test_the_scope_of_a_repair_is_a_top_level_function_the_file_has() -> None:
    assert fr.scope_function({"function": "quality"}, SOURCE) == "quality"
    for name in ("", "<module>", "Klass.method", "absent"):
        assert fr.scope_function({"function": name}, SOURCE) == ""
    assert "def damping(m, k, c)" in fr.signatures(SOURCE, "quality") and "def quality" not in fr.signatures(SOURCE, "quality")
    assert fr.function_source(SOURCE, "helper").startswith("def helper")


def test_a_test_must_define_a_test_function_and_parse() -> None:
    assert fr.reply_test(_block("def test_x():\n    assert 1\n")).startswith("def test_x")
    assert fr.reply_test("def test_y():\n    assert 1\n").startswith("def test_y")
    assert fr.reply_test(_block("x = 1\n")) == "" and fr.reply_test(_block("def test_x(:\n")) == "" and fr.reply_test("") == ""


def _run(tmp_path: Path, files: dict[str, str]) -> dict[str, fr.TestRun]:
    code = tmp_path / "code"
    code.mkdir(exist_ok=True)
    (code / "spring.py").write_text("def quality(m, w, c):\n    return m * w / c\n", encoding="utf-8")
    paths = []
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        paths.append(str(tmp_path / name))
    done = subprocess.run([sys.executable, "-B", "-c", fr.harness_source(str(code), paths)], capture_output=True, text=True,
                          cwd=tmp_path, timeout=60)
    return {Path(k).name: v for k, v in fr.parse_runs(done.stdout, paths).items()}


def test_the_harness_tells_a_failure_by_assertion_from_a_test_that_could_not_run(tmp_path: Path) -> None:
    runs = _run(tmp_path, {
        "passes.py": "import spring\n\ndef test_a():\n    assert spring.quality(2, 3, 2) == 3\n",
        "fails.py": "import spring\n\ndef test_a():\n    assert spring.quality(2, 3, 2) == 4, 'wrong by design'\n",
        "raises.py": "import spring\n\ndef test_a():\n    spring.quality(1, 1, 0)\n",
        "no_import.py": "import not_a_module_here\n\ndef test_a():\n    pass\n",
        "no_test.py": "x = 1\n",
        "mixed.py": "def test_a():\n    assert False, 'one'\n\ndef test_b():\n    raise KeyError('two')\n",
        # each test function is judged on its own: an error in one does not discard another's real assertion
        "mixed_code_first.py": "import spring\n\ndef test_a_errors():\n    spring.quality(1, 1, 0)\n\n"
                               "def test_b_asserts():\n    assert spring.quality(2, 3, 2) == 4, 'quality is wrong'\n"})
    assert runs["passes.py"].status == "pass"
    assert runs["fails.py"].status == "fail" and "wrong by design" in runs["fails.py"].detail
    assert runs["raises.py"].status == "error" and "ZeroDivisionError" in runs["raises.py"].detail, "a crash is not a demonstration"
    assert runs["no_import.py"].status == "error" and "ModuleNotFoundError" in runs["no_import.py"].detail
    assert runs["no_test.py"].status == "error"
    assert runs["mixed.py"].status == "fail" and "one" in runs["mixed.py"].detail, \
        "a test that errors shows nothing, and does not hide another test's failing assertion"
    mixed = runs["mixed_code_first.py"]
    assert mixed.status == "fail" and mixed.kind == "assertion" and "quality is wrong" in mixed.detail
    assert fr.parse_runs("nothing printed", ["a.py"])["a.py"].status == "error"


def test_a_failed_assertion_on_a_value_the_test_itself_made_nan_shows_nothing(tmp_path: Path) -> None:
    """A test compared the code with its own 0/0: every right repair was refused, as no code could pass it."""
    head = "import numpy as np\nimport spring\n\n"
    own = "def test_own():\n    want = np.sin(np.zeros(2)) / np.zeros(2)\n    assert np.allclose(spring.quality(2, 3, 2), want), 'differs'\n"
    wrong = "def test_wrong():\n    assert np.isclose(spring.quality(2, 3, 2), 4), 'wrong by design'\n"
    runs = _run(tmp_path, {
        "own.py": head + own,
        "loaded.py": head + "WANT = np.zeros(1) / np.zeros(1)\n\ndef test_a():\n    assert spring.quality(2, 3, 2) == WANT[0]\n",
        "wrong.py": head + wrong,
        "both.py": head + own + "\n" + wrong,
        "unused.py": head + "def test_a():\n    np.zeros(1) / np.zeros(1)\n    assert spring.quality(2, 3, 2) == 3\n",
        "unused_wrong.py": head + "def test_a():\n    spare = np.zeros(1) / np.zeros(1)\n    assert spring.quality(2, 3, 2) == 4\n",
        "too_large.py": head + "def test_a():\n    big = np.exp(np.array([1000.0]))\n    assert spring.quality(2, 3, 2) > big[0]\n",
        "helper.py": head + "def want():\n    return (np.zeros(1) / np.zeros(1))[0]\n\ndef test_a():\n    assert spring.quality(2, 3, 2) == want()\n",
        "held.py": head + "def test_a():\n    box = {'q': (np.zeros(1) / np.zeros(1))[0]}\n    assert spring.quality(2, 3, 2) == box['q']\n",
        "in_line.py": head + "def test_a():\n    assert np.isclose(spring.quality(2, 3, 2),\n                      np.zeros(1) / np.zeros(1))\n"})
    for name in ("own.py", "loaded.py", "in_line.py", "helper.py", "held.py"):
        assert (runs[name].status, runs[name].kind) == ("error", "own_nan"), runs[name]
        assert "not a number" in runs[name].detail and "zeros" in runs[name].detail
    assert runs["wrong.py"].status == "fail" and runs["wrong.py"].kind == "assertion"
    assert runs["both.py"].status == "fail" and "wrong by design" in runs["both.py"].detail, "another test's own fault hides nothing"
    assert runs["unused.py"].status == "pass"
    assert runs["unused_wrong.py"].status == runs["too_large.py"].status == "fail", "the value compared is a number"


def test_what_passed_before_must_still_pass_and_a_static_check_may_not_find_more() -> None:
    before = {"equation:E1": "pass", "finding:a": "pass", "finding:b": "fail"}
    assert fr.regressions(before, {"equation:E1": "pass", "finding:a": "fail", "finding:b": "pass"}) == ["finding:a"]
    assert fr.regressions(before, {"finding:a": "pass"}) == ["equation:E1"], "a check that was not run now is not a pass"
    assert fr.regressions(before, {**before, "finding:b": "error"}) == []
    assert fr.worse_static({"grid_keys": 1, "typed_constants": 0}, {"grid_keys": 1, "typed_constants": 1}) == ["typed_constants"]
    assert fr.worse_static({"grid_keys": 2}, {"grid_keys": 1}) == []


# --- the loop, with a scripted model --------------------------------------------------------------------------------------


class Run:
    """Everything the loop needs, in memory: a code folder, a record, scripted replies, and the counts on disk at each request."""

    def __init__(self, tmp_path: Path, issues: list[dict[str, Any]], replies: dict[str, list[str]], *, other: str = "") -> None:
        self.root = tmp_path
        self.code = tmp_path / "code"
        self.code.mkdir(parents=True)
        (self.code / "spring.py").write_text(SOURCE, encoding="utf-8")
        self.record: dict[str, Any] = {"issues": {}, "readings": [{"n": 1}]}
        for i in issues:
            full = {"id": i["id"], "kind": "quantity", "file": "spring.py", "function": "quality", "text": "quality is wrong",
                    "why": "w", "fix": "f", "severity": "high", "changes_result": True, "readings": [{"n": 1, "status": "open"}],
                    "demonstrated": None, "outcome": "open", "repairs": [], "tests": 0, "calls": {"test": 0, "repair": 0, "other": 0},
                    "rounds": 0, "wordings": [], **i}
            self.record["issues"][full["id"]] = full
        self.replies = {k: list(v) for k, v in replies.items()}
        self.asked: list[tuple[str, str, int]] = []
        self.prompts: list[str] = []
        self.static = {"grid_keys": 0}
        self.snapshot_now: dict[str, str] = {"equation:E1": "pass"}
        self.saves = 0
        self.keeps = ""
        self.other = other
        prompts = {"code_finding_test": string.Template("TEST $finding\n$code\n$problem"),
                   "code_review_repair": string.Template("REPAIR $finding\n$code\n$test\n$failure\n$how\n$problem")}
        self.env = fr.Env(
            root=tmp_path, code=self.code, record=self.record, save=self._save, ask=self._ask, run_tests=self._run_tests,
            snapshot=self._snapshot, static=lambda: dict(self.static), keeps=lambda old, new, rel: self.keeps, prompts=prompts,
            topic="a spring", equations="[]", scrub=lambda text: text, log=_Log(), package="", other=other, code_model="writer")

    def _save(self) -> None:
        self.saves += 1

    async def _ask(self, prompt: str, who: str, kind: str) -> str:
        self.prompts.append(prompt)
        self.asked.append((who, kind, int(self.record.get("finding_calls") or 0)))
        queue = self.replies.get(f"{who}:{kind}") or []
        return queue.pop(0) if queue else ""

    async def _run_tests(self, paths: list[str]) -> dict[str, fr.TestRun]:
        out = {}
        for p in paths:
            done = subprocess.run([sys.executable, "-B", "-c", fr.harness_source(str(self.code), [str(self.root / p)])],
                                  capture_output=True, text=True, cwd=self.root, timeout=60)
            out[p] = fr.parse_runs(done.stdout, [str(self.root / p)])[str(self.root / p)]
        return out

    async def _snapshot(self) -> dict[str, str]:
        out = dict(self.snapshot_now)
        accepted = list(self.record.get("accepted_tests") or [])
        if accepted:
            out.update({f"finding:{p}": r.status for p, r in (await self._run_tests(accepted)).items()})
        return out

    def go(self) -> list[str]:
        return asyncio.run(fr.repair_issues(self.env))


class _Log:
    def __getattr__(self, name: str) -> Any:
        return lambda *a, **k: None


FAILING = "import spring\n\ndef test_q():\n    assert spring.quality(2, 3, 2) == 3.5, 'the factor is wrong'\n"
GOOD = "def quality(m, w, c):\n    return m * w / c + 0.5\n"
BAD = "def quality(m, w, c):\n    return 7\n"


def test_a_failing_test_then_a_repair_that_passes_it_is_kept(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(GOOD)]})
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert issue["demonstrated"] is True and issue["outcome"] == "fixed" and issue["fixed_by"] == "writer"
    assert "m * w / c + 0.5" in (run.code / "spring.py").read_text(encoding="utf-8")
    assert run.record["accepted_tests"] == [issue["test"]] and issue["repairs"] == [
        {"try": 1, "by": "code", "model": "writer", "outcome": "accepted"}]
    assert [(w, k) for w, k, _n in run.asked] == [("code", "test"), ("code", "repair")]


PASSING = "import spring\n\ndef test_q():\n    assert spring.quality(2, 3, 2) is not None, 'nothing came back'\n"


def test_findings_of_an_agents_code_are_all_tested_and_the_shown_ones_handed_over_together(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}, {"id": "F-2"}, {"id": "F-3"}],
              {"code:test": [_block(FAILING), _block(PASSING), _block(PASSING)], "other:test": [_block(FAILING), _block(PASSING)]},
              other="reader")
    given: list[list[str]] = []
    run.env.hand_over = lambda shown: given.append([i["id"] for i in shown])
    assert run.go() == [] and given == [["F-1", "F-2"]], "every shown finding goes in one round"
    assert not any(kind == "repair" for _who, kind, _n in run.asked), "no model is asked to repair the agent's code"
    assert run.record["issues"]["F-2"]["demonstrated"] is True and run.record["issues"]["F-3"]["outcome"] == "not demonstrated"
    assert all(run.record["issues"][f]["test"] and run.record["issues"][f]["failure"] for f in given[0])


def test_a_finding_shown_before_is_handed_over_when_the_requests_are_spent(tmp_path: Path) -> None:
    from core import code_review

    shown = {"demonstrated": True, "failure_kind": fr._issues.ASSERTION, "test": "t.py", "failure": "f"}
    run = Run(tmp_path, [{"id": "F-1"}, {"id": "F-2", **shown}], {})
    run.record["finding_calls"] = code_review.MAX_FINDING_CALLS
    given: list[str] = []
    run.env.hand_over = lambda issues: given.extend(i["id"] for i in issues)
    run.go()
    assert given == ["F-2"] and run.asked == []


def test_a_test_the_other_model_is_asked_for_is_not_named_a_repair() -> None:
    from core.agent_build import writes_code

    for node in ("code_review", "oracle_review.code"):
        assert not writes_code(fr.request_node(node, "other", "test")) and writes_code(fr.request_node(node, "other", "repair"))
        assert fr.request_node(node, "other", "test").startswith(node + "."), "it goes to the model named for the step"
    assert fr.request_node("code_review", "code", "test") == "implement.finding_test"
    assert writes_code(fr.request_node("code_review", "code", "repair"))


SWALLOWS = ("import spring\n\ndef test_q():\n    try:\n        v = spring.quality(2, 3, 2)\n    except Exception:\n"
            "        v = None\n    assert v == 3.5, 'the factor is wrong'\n")


@pytest.mark.parametrize("text, refused", [
    (SWALLOWS, True),
    ("import spring\n\ndef _q():\n    try:\n        return spring.quality(1, 1, 0)\n    except ZeroDivisionError:\n"
     "        return None\n\ndef test_q():\n    assert _q() is not None\n", True),
    ("try:\n    import numpy\nexcept ImportError:\n    numpy = None\nimport spring\n\ndef test_q():\n"
     "    assert spring.quality(2, 3, 2) == 3.5\n", False),
    (FAILING, False)])
def test_a_test_that_calls_the_code_inside_try_except_is_no_proof(text: str, refused: bool) -> None:
    assert bool(fr.swallowed_call(text)) is refused


def test_the_real_tests_that_raise_again_in_their_except_are_still_run() -> None:
    # every finding test of the replayed quests catches an exception only to `assert False` on it, which the harness reads
    found = sorted((Path(__file__).parent / "fixtures" / "replay" / "finding_v2").glob("*/.fi/finding_tests/*.py"))
    assert len(found) >= 6
    for path in found:
        assert fr.swallowed_call(path.read_text(encoding="utf-8")) == "", path


def test_a_test_that_swallows_the_codes_error_is_refused_and_asked_for_once_more(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(SWALLOWS), _block(FAILING)], "code:repair": [_block(GOOD)]})
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert issue["demonstrated"] is True
    assert "try/except" in run.prompts[1], "the second request says why the first test was refused"
    # twice: no proof, and no third request
    run = Run(tmp_path / "again", [{"id": "F-1"}], {"code:test": [_block(SWALLOWS)] * 3})
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["demonstrated"] is False and "try/except" in issue["reason"]
    assert [k for _w, k, _n in run.asked] == ["test", "test"]
    # the test asked for again after an error at the gate is held to the same rule
    run = Run(tmp_path / "gate", [{"id": "F-1"}], {"code:test": [_block(SWALLOWS)]})
    issue = run.record["issues"]["F-1"]
    assert asyncio.run(fr.ask_again(run.env, issue, "spring.py", fr.TestRun("error", "NameError", place="test"))) is None
    assert "try/except" in issue["asked_again"]["outcome"]


def test_a_test_that_passes_on_the_current_code_leaves_the_finding_alone(tmp_path: Path) -> None:
    passing = "import spring\n\ndef test_q():\n    assert spring.quality(2, 3, 2) == 3\n"
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(passing)]})
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["demonstrated"] is False and issue["outcome"] == "not demonstrated"
    assert [k for _w, k, _n in run.asked] == ["test"], "no repair is asked for"
    assert (run.code / "spring.py").read_text(encoding="utf-8") == SOURCE


PASSING = "import spring\n\ndef test_q():\n    assert spring.quality(2, 3, 2) == 3\n"


def test_when_the_code_model_s_test_passes_the_other_model_is_asked_once_and_its_test_is_judged_the_same_way(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(PASSING)], "other:test": [_block(FAILING)],
                                          "code:repair": [_block(GOOD)]}, other="the-other")
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert [(w, k) for w, k, _n in run.asked] == [("code", "test"), ("other", "test"), ("code", "repair")]
    assert issue["demonstrated"] is True and issue["outcome"] == "fixed"
    assert issue["shown_by"] == "the-other" and issue["shown_by_role"] == "other", "the record says which model's test showed it"
    assert issue["calls"]["other_test"] == 1 and run.record["test_calls"] == 2 and run.record["finding_calls"] == 3
    assert run.prompts[0] == run.prompts[1], "the same request"


def test_a_test_the_code_model_wrote_that_shows_the_finding_never_asks_the_other_model(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(GOOD)]}, other="the-other")
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert [(w, k) for w, k, _n in run.asked] == [("code", "test"), ("code", "repair")]
    assert issue["shown_by"] == "writer" and issue["shown_by_role"] == "code"


def test_the_other_models_test_that_also_passes_leaves_the_finding_not_demonstrated(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(PASSING)], "other:test": [_block(PASSING)]}, other="the-other")
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["demonstrated"] is False and issue["outcome"] == "not demonstrated"
    assert issue["reason"] == "the test written for this finding passes on the current code"
    assert issue["other_test"] == {"model": "the-other", "outcome": "passes on the current code"}
    assert [(w, k) for w, k, _n in run.asked] == [("code", "test"), ("other", "test")], "no repair is asked for"


def test_the_other_models_test_is_refused_by_the_same_rules_as_the_code_models(tmp_path: Path) -> None:
    swallowing = ("import spring\n\ndef test_q():\n    try:\n        assert spring.quality(2, 3, 2) == 3.5\n"
                  "    except Exception:\n        pass\n")
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(PASSING)], "other:test": [_block(swallowing)] * 2}, other="the-other")
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "not demonstrated" and issue["other_test"]["model"] == "the-other"
    assert [(w, k) for w, k, _n in run.asked].count(("other", "test")) == 1, "one request, not a second try"


def test_the_other_models_test_request_is_counted_first_and_never_asked_again_after_a_resume(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(PASSING)] * 3, "other:test": [_block(PASSING)]}, other="the-other")
    run.go()
    issue = run.record["issues"]["F-1"]
    assert [n for w, _k, n in run.asked if w == "other"] == [2], "counted on disk before the request, with the code model's"
    # a resumed quest reads the record again: the other model's request is counted, so it is never asked a second time
    assert asyncio.run(fr.demonstrate(run.env, issue, "spring.py")) is False
    assert [w for w, _k, _n in run.asked].count("other") == 1 and issue["calls"]["other_test"] == 1


def test_the_other_models_test_request_obeys_the_quests_total(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import code_review as cr

    monkeypatch.setattr(cr, "MAX_FINDING_CALLS", 1)
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(PASSING)], "other:test": [_block(FAILING)]}, other="the-other")
    run.go()
    assert [(w, k) for w, k, _n in run.asked] == [("code", "test")]
    assert run.record["issues"]["F-1"]["outcome"] == "not demonstrated"


def test_a_failed_call_to_the_other_model_for_a_test_is_given_back_and_the_finding_stays_open(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(PASSING)]}, other="the-other")

    async def ask(prompt: str, who: str, kind: str) -> str:
        if who == "other":
            raise RuntimeError("the provider gave no answer")
        return _block(PASSING)

    run.env.ask = ask
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "open" and issue["not_asked"]["kind"] == "other_test"
    assert issue["calls"]["other_test"] == 0 and run.record["finding_calls"] == 1 and run.record["test_calls"] == 1


def test_a_run_killed_before_the_other_model_is_asked_goes_on_with_the_other_model(tmp_path: Path) -> None:
    """The code model's test passed; asked again after a resume it could write a failing one, and the finding would count as
    shown after a test that passed. On a changed code it is asked again."""
    run = Run(tmp_path, [{"id": "F-1"}], {}, other="the-other")
    save, killed = run.env.save, []

    def dies_once() -> None:
        save()
        if run.record["issues"]["F-1"].get("code_tries_over") and not killed:
            killed.append(True)
            raise KeyboardInterrupt

    asked: list[str] = []

    async def ask(prompt: str, who: str, kind: str) -> str:
        asked.append(who)
        return _block(PASSING)

    run.env.save, run.env.ask = dies_once, ask
    with pytest.raises(KeyboardInterrupt):
        run.go()
    issue = run.record["issues"]["F-1"]
    assert asked == ["code"] and issue["outcome"] == "open"
    assert asyncio.run(fr.demonstrate(run.env, issue, "spring.py")) is False and asked == ["code", "other"]
    path = run.env.code / "spring.py"
    path.write_text(path.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    asyncio.run(fr.demonstrate(run.env, issue, "spring.py"))
    assert asked == ["code", "other", "code"]


def test_the_record_counts_the_other_models_test_that_ran_when_the_code_models_tests_errored(tmp_path: Path) -> None:
    erroring = "import spring\n\ndef test_q():\n    raise RuntimeError('the test itself broke')\n"
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(erroring)] * 3, "other:test": [_block(PASSING)]}, other="the-other")
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["errored_only"] is False, "a test ran and passed, so the finding is not one no test could show"
    assert issue["reason"] == "the test written for this finding passes on the current code"
    assert issue["other_test"]["outcome"] == "passes on the current code"


def test_a_resume_after_the_code_models_requests_are_counted_asks_only_the_other_model(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1", "calls": {"test": fr.TEST_CALLS, "repair": 0, "other": 0}}], {"other:test": [_block(PASSING)]},
              other="the-other")
    run.record["finding_calls"] = run.record["test_calls"] = fr.TEST_CALLS
    issue = run.record["issues"]["F-1"]
    assert asyncio.run(fr.demonstrate(run.env, issue, "spring.py")) is False
    assert [(w, k) for w, k, _n in run.asked] == [("other", "test")]


def test_a_test_that_fails_once_and_passes_the_next_time_is_not_trusted(tmp_path: Path) -> None:
    flaky = ("import pathlib\nNOTE = pathlib.Path(__file__).with_suffix('.seen')\n\ndef test_q():\n"
             "    if not NOTE.exists():\n        NOTE.write_text('x')\n        assert False, 'first run only'\n")
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(flaky)] * 3})
    assert run.go() == []
    assert run.record["issues"]["F-1"]["outcome"] == "not demonstrated"
    assert [k for _w, k, _n in run.asked] == ["test"] * fr.TEST_CALLS


def test_a_repair_that_does_not_pass_its_own_test_is_undone(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(BAD), _block(GOOD)]})
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert [r["outcome"] for r in issue["repairs"]] == ["rejected", "accepted"]
    assert "the finding's own test still fails" in issue["repairs"][0]["why"]
    assert "return 7" not in (run.code / "spring.py").read_text(encoding="utf-8")


def test_a_repair_that_breaks_a_check_that_passed_is_undone_and_the_old_text_kept(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(GOOD)] * 3})
    seen: list[dict[str, str]] = []

    async def breaking() -> dict[str, str]:
        seen.append(dict(run.snapshot_now))
        return {"equation:E1": "pass"} if len(seen) == 1 else {"equation:E1": "fail"}

    run.env.snapshot = breaking
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "not repaired" and all(r["outcome"] == "rejected" for r in issue["repairs"])
    assert "it broke checks that passed before: equation:E1" in issue["repairs"][0]["why"]
    assert (run.code / "spring.py").read_text(encoding="utf-8") == SOURCE, "never a version that broke something"
    assert "accepted_tests" not in run.record or run.record["accepted_tests"] == []


def test_a_repair_that_adds_a_fault_to_a_static_check_or_loses_what_the_file_had_is_undone(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(GOOD)] * 3})
    counts = iter([{"grid_keys": 0}, {"grid_keys": 1}] + [{"grid_keys": 1}] * 10)
    run.env.static = lambda: next(counts)
    assert run.go() == []
    assert "it added faults to the static checks: grid_keys" in run.record["issues"]["F-1"]["repairs"][0]["why"]
    assert (run.code / "spring.py").read_text(encoding="utf-8") == SOURCE
    run2 = Run(tmp_path / "b", [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(GOOD)] * 3})
    run2.keeps = "it dropped `helper`, which the file had"
    assert run2.go() == []
    assert "it dropped `helper`" in run2.record["issues"]["F-1"]["repairs"][0]["why"]


def test_the_other_model_gets_one_try_after_the_code_model_s_and_its_name_is_recorded(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(BAD)] * 3,
                                          "other:repair": [_block(GOOD)]}, other="the-other")
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert [(r["by"], r["outcome"]) for r in issue["repairs"]] == [("code", "rejected")] * 3 + [("other", "accepted")]
    assert issue["fixed_by"] == "the-other" and issue["fixed_by_role"] == "other"
    assert issue["calls"] == {"test": 1, "repair": 3, "other": 1}


def test_with_no_other_model_the_tries_end_at_the_code_model_s(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(BAD)] * 5})
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "not repaired" and len(issue["repairs"]) == fr.REPAIR_CALLS
    assert not any(w == "other" for w, _k, _n in run.asked)


def test_every_request_is_counted_before_it_is_made_and_the_quest_total_is_a_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import code_review as cr

    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(BAD)] * 5})
    run.go()
    assert [n for _w, _k, n in run.asked] == list(range(1, len(run.asked) + 1)), "the count includes the request being made"
    monkeypatch.setattr(cr, "MAX_FINDING_CALLS", 2)
    run2 = Run(tmp_path / "b", [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [_block(BAD)] * 5})
    run2.go()
    assert len(run2.asked) == 2 and run2.record["finding_calls"] == 2


def test_issues_are_taken_in_rank_order_and_one_that_changes_nothing_waits_for_the_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = [{"id": "F-minor", "changes_result": False, "severity": "high", "function": "helper"},
             {"id": "F-low", "changes_result": True, "severity": "low", "function": "damping"},
             {"id": "F-top", "changes_result": True, "severity": "high", "function": "quality"}]
    tests = {"quality": FAILING.replace("3.5", "99"),
             "damping": "import spring\n\ndef test_d():\n    assert spring.damping(1, 1, 1) == 99\n",
             "helper": "import spring\n\ndef test_h():\n    assert spring.helper(1) == 99\n"}
    order: list[str] = []

    class Ordered(Run):
        async def _ask(self, prompt: str, who: str, kind: str) -> str:
            self.asked.append((who, kind, int(self.record.get("finding_calls") or 0)))
            name = re.search(r"the function `(\w+)`", prompt).group(1)  # type: ignore[union-attr]
            if kind == "test":
                order.append(name)
                return _block(tests[name])
            return ""

    run = Ordered(tmp_path, items, {})
    run.go()
    assert order == ["quality", "damping", "helper"], "what changes a result first, the one that changes nothing last"
    # The ones that change nothing are repaired only while the quest has used less than half its requests.
    monkeypatch.setattr(fr, "MINOR_LIMIT", 0)
    order.clear()
    run2 = Ordered(tmp_path / "b", items, {})
    run2.go()
    assert order == ["quality", "damping"]
    assert "recorded, not repaired" in run2.record["issues"]["F-minor"]["note"]
    assert run2.record["issues"]["F-minor"]["outcome"] == "open"


def test_a_contradiction_of_the_plan_is_never_an_issue_for_the_code(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1", "plan_conflict": True}], {"code:test": [_block(FAILING)]})
    assert run.go() == [] and run.asked == []


def test_an_issue_with_no_file_in_the_code_is_not_demonstrated(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1", "file": "gone.py"}], {})
    assert run.go() == [] and run.asked == []
    assert run.record["issues"]["F-1"]["outcome"] == "not demonstrated"


def test_a_finding_that_names_no_function_is_repaired_in_its_file_as_a_whole(tmp_path: Path) -> None:
    whole = "# file: spring.py\n" + SOURCE.replace("return m * w / c", "return m * w / c + 0.5")
    run = Run(tmp_path, [{"id": "F-1", "function": ""}], {"code:test": [_block(FAILING)], "code:repair": [_block(whole)]})
    assert run.go() == ["spring.py"]
    assert run.record["issues"]["F-1"]["outcome"] == "fixed" and "(the function" not in run.prompts[1]
    assert "m * w / c + 0.5" in (run.code / "spring.py").read_text(encoding="utf-8")


def test_the_accepted_state_is_the_baseline_for_the_next_issue(tmp_path: Path) -> None:
    items = [{"id": "F-a", "function": "quality"}, {"id": "F-b", "function": "damping", "severity": "medium"}]
    second = "import spring\n\ndef test_d():\n    assert spring.damping(1, 1, 1) == 99\n"
    damp = "def damping(m, k, c):\n    return 99\n"
    run = Run(tmp_path, items, {"code:repair": [_block(GOOD), _block(damp)]})
    replies = iter([_block(FAILING), _block(second)])

    async def ask(prompt: str, who: str, kind: str) -> str:
        run.asked.append((who, kind, 0))
        return next(replies) if kind == "test" else (run.replies["code:repair"].pop(0))

    run.env.ask = ask
    assert run.go() == ["spring.py"]
    assert run.record["accepted_tests"] == [i["test"] for i in run.record["issues"].values()]
    assert cf.FIXED == "fixed" and all(i["outcome"] == "fixed" for i in run.record["issues"].values())


def test_a_reply_may_replace_only_the_function_the_finding_is_about_and_add_helpers() -> None:
    skipped: list[str] = []
    reply = _block("def quality(m, w, c):\n    return m * w / (c + 1)\n\n\ndef damping(m, k, c):\n    return 0\n\n\n"
                   "def _extra(x):\n    return x\n")
    new, names, why = fr.splice(SOURCE, reply, {"quality"}, skipped)
    assert why == "" and names == ["quality", "_extra"] and skipped == ["damping"]
    assert "(c + 1)" in new and "def _extra" in new
    assert "return c / (2.0 * math.sqrt(m * k))" in new, "the unrelated function is as it was"
    assert "return 0" not in new
    # A reply that does not define the function the finding is about changes nothing.
    none, _n, why = fr.splice(SOURCE, _block("def damping(m, k, c):\n    return 0\n"), {"quality"}, [])
    assert none is None and "does not define the function the finding is about" in why


METHODS = '''class Spring:
    def stiffness(self, k):
        return k

    def damping(self, c):
        return c

    def total(self, k, c):
        def inner(x):
            return x
        return inner(k) + c
'''


def test_the_other_functions_of_a_file_are_compared_one_by_one_including_methods_and_nested_ones() -> None:
    assert fr.other_functions_changed(METHODS, METHODS, "Spring.stiffness") == []
    edited = METHODS.replace("return k\n", "return k * 2\n", 1)
    assert fr.other_functions_changed(METHODS, edited, "Spring.stiffness") == []
    assert fr.other_functions_changed(METHODS, edited, "Spring.damping") == ["Spring.stiffness"]
    nested = METHODS.replace("            return x\n", "            return x + 1\n")
    assert fr.other_functions_changed(METHODS, nested, "Spring.total.inner") == []
    # a nested function counts as the function it sits in: a change to it is a change to that function, never a second one
    assert fr.other_functions_changed(METHODS, nested, "Spring.total") == []
    assert fr.other_functions_changed(METHODS, nested, "Spring.stiffness") == ["Spring.total"]
    both = nested.replace("        return inner(k) + c\n", "        return inner(k) + c * 1.0\n")
    assert fr.other_functions_changed(METHODS, both, "") == ["Spring.total"]
    assert fr.other_functions_changed(METHODS, both, "Spring.total.inner") == []
    gone = METHODS.replace("    def damping(self, c):\n        return c\n\n", "")
    assert fr.other_functions_changed(METHODS, gone, "Spring.stiffness") == ["Spring.damping"]


NESTED = '''def spread(table):
    def f(key):
        return table.get(key)
    return [f(k) for k in table]


def level(table):
    return sum(table.values())
'''


def test_a_finding_that_names_no_function_may_change_one_function_and_the_function_nested_in_it() -> None:
    issue = {"function": "", "quantity": "spread"}
    one = (NESTED.replace("        return table.get(key)\n", "        v = table.get(key)\n        return None if v is None else float(v)\n")
           .replace("    return [f(k) for k in table]\n", "    out = [f(k) for k in table]\n    return out\n"))
    assert fr.outside_scope(NESTED, one, issue) == ""
    assert fr.put_back_outside(NESTED, one, issue) == (one, "")
    # known positive: two separate top-level functions changed, with none named, is still refused as a whole
    two = one.replace("    return sum(table.values())\n", "    return sum(table.values()) + 0\n")
    why = fr.outside_scope(NESTED, two, issue)
    assert "may change one existing function" in why and "`level`" in why and "`spread`" in why
    assert fr.put_back_outside(NESTED, two, issue) == (None, why)


def test_a_finding_that_names_no_function_may_change_a_function_and_what_flows_into_it() -> None:
    """A result a run lacks is computed in one function and returned by the one that calls it: the finding's own test asks for
    both, so a repair that changed both was refused at every try."""
    old = ("def points(kind):\n    return [1.0, 2.0]\n\n\ndef run(cell):\n    xs = points(cell['kind'])\n    return {'total': sum(xs)}\n\n\n"
           "def other(cell):\n    return cell['kind']\n")
    issue = {"function": "", "quantity": "largest"}
    new = (old.replace("    return [1.0, 2.0]\n", "    return [0.0] if kind == 'centre' else [1.0, 2.0]\n")
           .replace("{'total': sum(xs)}", "{'total': sum(xs), 'largest': max(xs)}"))
    assert fr.put_back_outside(old, new, issue) == (new, "")
    # known positive: a function on no line with the others is still another change
    wide = new.replace("    return cell['kind']\n", "    return cell['kind'] * 2\n")
    assert "may change one existing function" in fr.outside_scope(old, wide, issue)
    assert fr.put_back_outside(old, wide, issue)[0] is None
    # a call the reply itself adds does not make the other function part of the change
    joined = wide.replace("'largest': max(xs)", "'largest': max(xs), 'kind': other(cell)")
    assert "may change one existing function" in fr.outside_scope(old, joined, issue)


def test_a_repair_of_a_method_that_alters_another_function_is_rejected_and_one_that_does_not_is_kept(tmp_path: Path) -> None:
    test = "import spring\n\ndef test_s():\n    assert spring.Spring().stiffness(1) == 2, 'doubled'\n"
    run = Run(tmp_path, [{"id": "F-1", "function": "Spring.stiffness"}], {})
    (run.code / "spring.py").write_text(METHODS, encoding="utf-8")
    both = "# file: spring.py\n" + METHODS.replace("return k\n", "return k * 2\n", 1).replace("return c\n", "return c + 1\n", 1)
    only = "# file: spring.py\n" + METHODS.replace("return k\n", "return k * 2\n", 1)
    run.replies = {"code:test": [_block(test)], "code:repair": [_block(both), _block(only)]}
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert [r["outcome"] for r in issue["repairs"]] == ["rejected", "accepted"]
    assert "which the finding is not about (only `Spring.stiffness` may change)" in issue["repairs"][0]["why"]
    text = (run.code / "spring.py").read_text(encoding="utf-8")
    assert "return k * 2" in text and "return c + 1" not in text


def test_an_accepted_repair_is_a_commit_and_a_refused_one_is_kept_on_a_side_reference(tmp_path: Path) -> None:
    import shutil
    import subprocess

    from core import code_project

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    test = "import spring\n\ndef test_s():\n    assert spring.Spring().stiffness(1) == 2, 'doubled'\n"
    run = Run(tmp_path, [{"id": "F-1", "function": "Spring.stiffness", "quantity": "stiffness"}], {})
    (run.code / "spring.py").write_text(METHODS, encoding="utf-8")
    assert code_project.record_change(run.root, "code written")
    both = METHODS.replace("return k\n", "return k * 2\n", 1).replace("return c\n", "return c + 1\n", 1)
    only = METHODS.replace("return k\n", "return k * 2\n", 1)
    run.replies = {"code:test": [_block(test)],
                   "code:repair": [_block("# file: spring.py\n" + both), _block("# file: spring.py\n" + only)]}
    assert run.go() == ["spring.py"]

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=run.code, capture_output=True, text=True, encoding="utf-8").stdout

    assert "finding repair accepted: F-1 (Spring.stiffness; stiffness)" in git("log", "--format=%s", "-1")
    assert git("show", "HEAD:spring.py").rstrip() == only.rstrip()
    refused = git("log", "--format=%s", "-1", "refs/fi/refused/F-1-1")
    assert "finding repair refused: F-1" in refused and "not about" in refused
    assert git("show", "refs/fi/refused/F-1-1:spring.py").rstrip() == both.rstrip()
    # the side commit hangs off the history as it was; it is not on the branch
    assert git("rev-parse", "refs/fi/refused/F-1-1^") == git("rev-parse", "HEAD~1")
    assert "refs/fi/refused" not in git("branch", "-a")
    assert git("status", "--porcelain").strip() == ""


FRAMED = "import math\n\nTHRESHOLD = 0.5\n\n\n" + METHODS.replace("class Spring:\n", "class Spring:\n    LIMIT = 3\n\n")


def test_what_a_repair_changes_outside_the_functions_is_found() -> None:
    assert fr.frame_changes(FRAMED, FRAMED) == []
    assert fr.frame_changes(FRAMED, FRAMED.replace("THRESHOLD = 0.5", "THRESHOLD = 0.8"))  # a module constant
    assert fr.frame_changes(FRAMED, FRAMED.replace("LIMIT = 3", "LIMIT = 4"))  # a class-level assignment
    assert fr.frame_changes(FRAMED, FRAMED.replace("import math\n", "import cmath\n"))  # an import taken out
    assert fr.frame_changes(FRAMED, FRAMED + "\nTHRESHOLD2 = 1\n")  # a new top-level statement
    # Allowed: a new import of a module that binds no name the file has, a new helper function, a new class.
    assert fr.frame_changes(FRAMED, "import os\n" + FRAMED + "\n\ndef _help(x):\n    return x\n") == []
    assert fr.frame_changes(FRAMED, FRAMED + "\n\nclass Extra:\n    SIZE = 1\n") == []
    # Not allowed: an import that rebinds a name the file already has.
    assert fr.frame_changes(FRAMED, FRAMED + "\nfrom os import path as THRESHOLD\n")
    assert fr.frame_changes(FRAMED, "import numpy as math\n" + FRAMED.replace("import math\n", ""))


def test_a_docstring_that_runs_nothing_is_not_a_change_outside_the_functions() -> None:
    doc_old = '"""The old docstring."""\n' + FRAMED
    assert fr.frame_changes(doc_old, doc_old.replace("The old docstring.", "The new docstring.")) == []  # a module docstring
    cls_old = FRAMED.replace("class Spring:\n", 'class Spring:\n    """A spring."""\n', 1)
    assert fr.frame_changes(cls_old, cls_old.replace("A spring.", "A stiff spring.")) == []  # a class docstring
    assert fr.frame_changes(FRAMED, doc_old) == []  # a docstring added
    assert fr.frame_changes(doc_old, FRAMED) == []  # a docstring removed
    # Not allowed: a bare statement that does run something, or a bare number, at module level.
    assert fr.frame_changes(FRAMED, FRAMED + '\nsetup()\n')
    assert fr.frame_changes(FRAMED, FRAMED + '\nprint("x")\n')
    assert fr.frame_changes(FRAMED, FRAMED + "\n42\n")


def test_a_module_level_change_beside_a_method_repair_is_put_back_and_a_class_attribute_change_refuses_it(tmp_path: Path) -> None:
    test = "import spring\n\ndef test_s():\n    assert spring.Spring().stiffness(1) == 2, 'doubled'\n"
    run = Run(tmp_path, [{"id": "F-1", "function": "Spring.stiffness"}], {})
    (run.code / "spring.py").write_text(FRAMED, encoding="utf-8")
    fixed = FRAMED.replace("return k\n", "return k * 2\n", 1)
    bad = ["# file: spring.py\n" + fixed.replace("THRESHOLD = 0.5", "THRESHOLD = 0.8"),
           "# file: spring.py\n" + fixed.replace("LIMIT = 3", "LIMIT = 4"),
           "# file: spring.py\n" + fixed.replace("import math\n", "import cmath as math\n")]
    good = "# file: spring.py\n" + "import os\n" + fixed
    # A change inside the method's own class cannot be told apart from the method (the class is one statement of the
    # module): the reply is refused as a whole, as before.
    run.replies = {"code:test": [_block(test)], "code:repair": [_block(bad[1])] * 3}
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert [r["outcome"] for r in issue["repairs"]] == ["rejected"] * 3
    assert all("which the finding is not about" in r["why"] for r in issue["repairs"])
    # Each change outside the class is put back as the file had it and named; the finding's test decides on the rest.
    for n, reply in enumerate(bad[::2]):
        run = Run(tmp_path / str(n), [{"id": "F-1", "function": "Spring.stiffness"}], {})
        (run.code / "spring.py").write_text(FRAMED, encoding="utf-8")
        run.replies = {"code:test": [_block(test)], "code:repair": [_block(reply)]}
        assert run.go() == ["spring.py"]
        issue = run.record["issues"]["F-1"]
        assert [r["outcome"] for r in issue["repairs"]] == ["accepted"]
        assert "which the finding is not about" in issue["repairs"][0]["outside_scope"][0]
        text = (run.code / "spring.py").read_text(encoding="utf-8")
        assert "THRESHOLD = 0.5" in text and "LIMIT = 3" in text and "import math\n" in text and "return k * 2" in text
    run = Run(tmp_path / "good", [{"id": "F-1", "function": "Spring.stiffness"}], {})
    (run.code / "spring.py").write_text(FRAMED, encoding="utf-8")
    run.replies = {"code:test": [_block(test)], "code:repair": [_block(good)]}
    assert run.go() == ["spring.py"]
    assert "outside_scope" not in run.record["issues"]["F-1"]["repairs"][0]
    assert "import os" in (run.code / "spring.py").read_text(encoding="utf-8")


def test_a_reply_that_changes_a_module_constant_has_it_ignored_when_one_function_is_spliced() -> None:
    source = "import math\n\nTHRESHOLD = 0.5\n\n\ndef quality(m, w, c):\n    return m * w / c\n"
    reply = _block("import math\nimport cmath as math\nimport os\n\nTHRESHOLD = 0.8\n\n\n"
                   "def quality(m, w, c):\n    return m * w / (c + 1)\n")
    new, names, why = fr.splice(source, reply, {"quality"}, [])
    assert why == "" and names == ["quality"]
    assert "THRESHOLD = 0.5" in new and "0.8" not in new, "a statement that is not a function is never applied"
    assert "import os" in new and "cmath" not in new, "a new module is brought in; an import that rebinds a name is not"
    assert "(c + 1)" in new


def test_a_finding_that_names_no_function_may_change_one_function_and_only_the_values_it_speaks_of(tmp_path: Path) -> None:
    base = "SCALE = 2.0\nOFFSET = 1.0\n\n" + SOURCE
    one = base.replace("return m * w / c", "return m * w / c + 0.5")
    two = one.replace("return x\n", "return x * 3\n")  # also changes `helper`, which the finding does not name
    other_value = one.replace("OFFSET = 1.0", "OFFSET = 9.0")  # a value the finding does not speak of
    run = Run(tmp_path, [{"id": "F-1", "function": "", "quantity": "SCALE"}], {})
    (run.code / "spring.py").write_text(base, encoding="utf-8")
    spoken = one.replace("SCALE = 2.0", "SCALE = 3.0")  # the value the finding speaks of may change
    run.replies = {"code:test": [_block(FAILING)],
                   "code:repair": [_block("# file: spring.py\n" + two), _block("# file: spring.py\n" + other_value),
                                   _block("# file: spring.py\n" + spoken)]}
    assert run.go() == ["spring.py"]
    repairs = run.record["issues"]["F-1"]["repairs"]
    # two functions changed with none named: FI cannot tell which is the repair, so the reply is refused as a whole; a value
    # the finding does not speak of is put back and named, and the test decides on the rest (here it passes)
    assert [r["outcome"] for r in repairs] == ["rejected", "accepted"]
    assert "may change one existing function" in repairs[0]["why"]
    assert "does not speak of" in repairs[1]["outside_scope"][0]
    text = (run.code / "spring.py").read_text(encoding="utf-8")
    assert "SCALE = 2.0" in text and "OFFSET = 1.0" in text and "return x\n" in text and "+ 0.5" in text
    run = Run(tmp_path / "spoken", [{"id": "F-1", "function": "", "quantity": "SCALE"}], {})
    (run.code / "spring.py").write_text(base, encoding="utf-8")
    run.replies = {"code:test": [_block(FAILING)], "code:repair": [_block("# file: spring.py\n" + spoken)]}
    assert run.go() == ["spring.py"]
    assert "outside_scope" not in run.record["issues"]["F-1"]["repairs"][0]
    assert "SCALE = 3.0" in (run.code / "spring.py").read_text(encoding="utf-8")


def test_only_code_names_of_a_finding_count_never_the_plain_words_of_its_prose() -> None:
    issue = {"quantity": "SCALE", "function": "", "wordings": [
        "the simulation data is missing and the value of `OFFSET` is wrong; max_dose is unused, see E5"]}
    names = fr.issue_names(issue)
    assert {"SCALE", "OFFSET", "max_dose", "E5"} <= names
    assert not names & {"data", "is", "the", "value", "missing", "simulation"}


RESULT = 'THRESHOLD = 0.5\nresult = {"missing_probability": 0.0, "merged_probability": 0.0, "n": 3}\n'


def test_a_result_dict_entry_of_the_findings_quantity_may_change_and_no_other_value_of_it() -> None:
    issue = {"function": "<module>", "quantity": "missingprobability", "quantities": ["missingprobability"]}
    entry = RESULT.replace('"missing_probability": 0.0', '"missing_probability": 0.25')
    assert fr.unspoken_frame_changes(RESULT, entry, issue) == []
    added = RESULT.replace('"n": 3}', '"n": 3, "missing_count": 4}')
    assert fr.unspoken_frame_changes(RESULT, entry.replace('"n": 3}', '"n": 3, "missing_count": 4}'), issue)
    assert fr.unspoken_frame_changes(RESULT, added, issue), "an entry of another name is not the finding's"
    other = entry.replace('"merged_probability": 0.0', '"merged_probability": 0.4')  # another entry's value changes too
    assert fr.unspoken_frame_changes(RESULT, other, issue)
    assert fr.unspoken_frame_changes(RESULT, entry.replace("THRESHOLD = 0.5", "THRESHOLD = 0.9"), issue)
    # A statement that is not a dict literal but sets an entry of the quantity.
    sub_old, sub_new = 'result = {}\nresult["missing_probability"] = 0.0\n', 'result = {}\nresult["missing_probability"] = 0.3\n'
    assert fr.unspoken_frame_changes(sub_old, sub_new, issue) == []
    assert fr.unspoken_frame_changes(sub_old.replace("missing", "merged"), sub_new.replace("missing", "merged"), issue)
    assert fr.unspoken_frame_changes(RESULT, entry, {"function": "<module>"}), "no quantity, no entry allowed"


def test_a_finding_that_names_no_function_may_change_the_entry_of_its_quantity_in_a_module_level_dict(tmp_path: Path) -> None:
    base = RESULT + SOURCE
    failing = "import spring\n\ndef test_q():\n    assert spring.result['missing_probability'] == 0.25, 'the entry is wrong'\n"
    entry = base.replace('"missing_probability": 0.0', '"missing_probability": 0.25')
    other = entry.replace('"merged_probability": 0.0', '"merged_probability": 0.4')
    untouched = base.replace("return m * w / c", "return m * w / c + 0.5")  # the entry is not repaired: the test fails
    run = Run(tmp_path, [{"id": "F-1", "function": "<module>", "quantity": "missingprobability"}], {})
    (run.code / "spring.py").write_text(base, encoding="utf-8")
    run.replies = {"code:test": [_block(failing)],
                   "code:repair": [_block("# file: spring.py\n" + other),
                                   _block("# file: spring.py\n" + untouched), _block("# file: spring.py\n" + entry)]}
    assert run.go() == ["spring.py"]
    repairs = run.record["issues"]["F-1"]["repairs"]
    assert [r["outcome"] for r in repairs] == ["rejected", "rejected", "accepted"]
    assert "does not speak of" in repairs[0]["why"]
    assert "test still fails" in repairs[1]["why"]
    text = (run.code / "spring.py").read_text(encoding="utf-8")
    assert '"missing_probability": 0.25' in text and '"merged_probability": 0.0' in text and "THRESHOLD = 0.5" in text


def test_only_the_findings_own_quantity_entries_may_change_at_module_level() -> None:
    issue = {"function": "<module>", "quantity": "missingprobability"}
    q = '"missing_probability"'

    def changes(old: str, new: str) -> list[str]:
        return fr.unspoken_frame_changes(old, new, issue)

    # A call that merely holds a dict, a statement that reads the entry, a deleted statement: not the quantity's entry.
    assert changes(f'CONFIG = build({{{q}: 0, "k": "a"}})\n', 'CONFIG = build({"k": "b"})\n')
    assert changes(f"TOTAL = f(d[{q}], x)\n", "TOTAL = x * 100\n")
    assert changes(f"result = {{}}\nresult[{q}] = 0.0\n", "result = {}\n")
    # The one subscript of the quantity may be set or added to; another subscript may not.
    assert changes(f"result = {{}}\nresult[{q}] = 0.0\n", f"result = {{}}\nresult[{q}] = 0.3\n") == []
    assert changes(f"result = {{}}\nresult[{q}] += 1\n", f"result = {{}}\nresult[{q}] += 2\n") == []
    assert changes(f"result = {{}}\nresult[{q}] = 0.0\n", f"result = {{}}\nother[{q}] = 0.0\n")
    kept = f"result = {{}}\nresult[{q}] = 0.0\n"  # the quantity's entry stays and another name's, or another key, is added
    assert changes(kept, kept + f"other[{q}] = 0.0\n")
    assert changes(kept, kept + 'result["other_quantity"] = 0.0\n')
    # A ** entry added to the dict may overwrite others; one that was there already is unchanged.
    base = f'result = {{{q}: 0.0, "merged": 0.0}}\n'
    assert changes(base, f'result = {{{q}: 0.1, "merged": 0.0, **{{"merged": 99}}}}\n')
    spread = f"result = {{{q}: 0.0, **extra}}\n"
    assert changes(spread, f"result = {{{q}: 0.1, **extra}}\n") == []
    # An assignment inside a function is not the module-level one it shares a text with.
    local = f"def f():\n    result = {{{q}: 0.1}}\n"
    assert changes(f"result = {{{q}: 0.0}}\n{local}", local), "the module-level one is gone; its function-local twin is not it"
    # Chained or tuple targets are not a plain result dict.
    assert changes(f"result = cache = {{{q}: 0.0}}\n", f"result = {{{q}: 0.1}}\n")
    assert changes(f"result, other = {{{q}: 0.0}}, 1\n", f"result, other = {{{q}: 0.1}}, 1\n")
    assert changes(f"result = cache = {{{q}: 0.0}}\n", f"result = cache = {{{q}: 0.1}}\n") == []
    # An added key must be a static string that the dict does not have; a computed or repeated one can overwrite an entry.
    assert changes(base, f'result = {{{q}: 0.1, "merged": 0.0, "extra": 1}}\n'), "a key of another name is not the finding's"
    assert changes(base, f'result = {{{q}: 0.1, "merged": 0.0, name: 1}}\n')
    assert changes(base, f'result = {{{q}: 0.1, "merged": 0.0, "new": 1, "new": 2}}\n')
    # A repeated key is refused even when the dict already had it: which copy wins must not decide the repair. A key that
    # is new is refused by the rule that no other key is added, so only this case reaches the repeated-key rule.
    twice = f'result = {{{q}: 0.0, "merged": 0.0, "merged": 0.0}}\n'
    assert changes(twice, twice.replace(f"{q}: 0.0", f"{q}: 0.1")), "a repeated key is not a plain result dict"


def test_the_entries_a_module_level_dict_had_keep_their_order_and_a_spread_is_never_new() -> None:
    issue = {"function": "<module>", "quantity": "missingprobability"}
    q = '"missing_probability"'
    two = f"result = {{**a, **b, {q}: 0.0}}\n"

    def changes(new: str) -> list[str]:
        return fr.unspoken_frame_changes(two, new, issue)

    assert changes(f"result = {{**b, **a, {q}: 0.1}}\n")
    assert changes(f"result = {{{q}: 0.1, **a, **b}}\n")
    assert changes(f'result = {{**a, **b, "extra": 1, {q}: 0.1}}\n')
    assert changes(f"result = {{**a, **b, {q}: 0.1, **c}}\n")
    assert changes(f'result = {{**a, **b, {q}: 0.1, "extra": 1}}\n')
    assert changes(f'result = {{**a, **b, {q}: 0.1, "new": 1, "new": 2}}\n'), "a new key given twice"


def test_what_a_repair_adds_at_module_level_is_the_findings_quantity_entry_or_a_helper_and_nothing_else() -> None:
    issue = {"function": "<module>", "quantity": "missingprobability"}
    q = '"missing_probability"'
    old = f"import math\nTHRESHOLD = 0.5\nresult = {{{q}: 0.0}}\nresult[{q}] = 0.0\n"

    def changes(new: str) -> list[str]:
        return fr.unspoken_frame_changes(old, new, issue)

    assert changes(old) == []
    for bad in ('result["unspoken_metric"] = 999.0\n', "THRESHOLD2 = 0.9\n", "print(1)\n", f"other[{q}] = 0.0\n",
                f"result[{q}], result['k'] = 1, 2\n", "import math as THRESHOLD\n", "import numpy as math\n"):
        got = changes(old + bad)
        assert got and "added" in got[0], bad
    # Allowed: a helper function or class, an import of a new module, the quantity's entry on a name the file has.
    assert changes(old + "def _help(x):\n    return x\n") == []
    assert changes(old + "class K:\n    LIMIT = 3\n") == []
    assert changes("import os\n" + old) == []
    assert changes(old + f"result[{q}] += 0.1\nresult[{q}]: float = 0.1\n") == []
    # An added statement does not hide as the replacement of one that went.
    assert changes(old.replace(f"result[{q}] = 0.0\n", 'result["k"] = 1\n'))
    assert changes(old.replace("THRESHOLD = 0.5", "THRESHOLD = 0.5\nTHRESHOLD = 0.9"))
    # Setting the quantity's entry again while another name's entry is added is refused as well.
    assert changes(old.replace(f"result[{q}] = 0.0\n", f"result[{q}] = 0.3\nother[{q}] = 0.0\n"))


def test_a_dict_that_holds_the_quantity_is_held_to_its_entries_even_when_the_finding_names_the_container() -> None:
    issue = {"function": "<module>", "quantity": "missingprobability", "summary": "the `result` dictionary reports it as zero"}
    q = '"missing_probability"'
    old = f'result = {{{q}: 0.0, "merged": 0.0}}\n'
    assert fr.unspoken_frame_changes(old, f'result = {{{q}: 0.3, "merged": 0.0}}\n', issue) == []
    assert fr.unspoken_frame_changes(old, f'result = {{{q}: 0.3, "merged": 5.0}}\n', issue)
    assert fr.unspoken_frame_changes(old, 'result = {"other": 1}\n', issue)
    # A statement that is not such a dict keeps the allowance of a name the finding speaks of.
    assert fr.unspoken_frame_changes("result = build(1)\n", "result = build(2)\n", issue) == []
    # A walrus in the dict binds a name that is not seen.
    assert fr.unspoken_frame_changes(old, f'result = {{{q}: (z := 1), "merged": 0.0}}\n', issue)


def test_a_quantity_entry_may_stand_where_the_old_one_stood_and_a_new_class_is_checked() -> None:
    issue = {"function": "<module>", "quantity": "missingprobability"}
    q = '"missing_probability"'
    old = f'result = {{"a": 1, {q}: 0.0, "b": 2}}\n'
    assert fr.unspoken_frame_changes(old, 'result = {"a": 1, "Missing_Probability": 0.3, "b": 2}\n', issue) == []
    assert fr.unspoken_frame_changes(old, 'result = {"b": 2, "Missing_Probability": 0.3, "a": 1}\n', issue)
    base = f"result = {{{q}: 0.0}}\n"
    assert fr.unspoken_frame_changes(base, base + "from os import *\n", issue), "a star import binds names unseen"
    assert fr.unspoken_frame_changes(base, base + "class K:\n    LIMIT = 3\n    def f(self):\n        return 1\n", issue) == []
    for body in ('    result["k"] = 1\n', "    print(1)\n", "    global result\n", "    del x\n", "    A = (z := 1)\n", "    a[0] = 1\n"):
        assert fr.unspoken_frame_changes(base, base + "class K:\n" + body, issue), body
    assert fr.unspoken_frame_changes(base, base + f"result[{q}] = (z := 1)\n", issue)


def test_an_added_entry_goes_only_to_a_name_that_already_holds_the_findings_quantity() -> None:
    issue = {"function": "<module>", "quantity": "missingprobability"}
    q = '"missing_probability"'
    old = f"result = {{{q}: 0.0}}\ncache = {{}}\n"
    assert fr.unspoken_frame_changes(old, old + f"result[{q}] = 0.3\n", issue) == []
    assert fr.unspoken_frame_changes(old, old + f"cache[{q}] = 0.0\n", issue), "cache holds no entry of the quantity"
    assert fr.unspoken_frame_changes(old + f"cache[{q}] = 1\n", old + f"cache[{q}] = 1\ncache[{q}] += 1\n", issue) == []


# --- the environment a finding test runs in ----------------------------------------------------------------------------------

LOADS = ('import json, os\n\nwith open(os.environ["FI_TRIALS"]) as h:\n    CELLS = json.load(h)["cells"]\n\n\n'
         'def n_cells():\n    return len(CELLS)\n')
BARE = 'import os\n\nPATH = os.environ["FI_TRIALS"]\n\n\ndef n_cells():\n    return 0\n'
# reads the run's file when called, and runs its analysis only as a script
GUARDED = ('import json, os\n\nPATH = os.environ["FI_TRIALS"]\n\n\ndef n_cells():\n    with open(PATH) as h:\n'
           '        return len(json.load(h)["cells"])\n\n\nif __name__ == "__main__":\n    print(n_cells())\n')


def _run_finding_test(root: Path, test: str, **kw: Any) -> fr.TestRun:
    (root / "code").mkdir(exist_ok=True)
    (root / "t.py").write_text(test, encoding="utf-8")
    env = {**__import__("os").environ, **fr.run_environment(root, **kw)}
    ran = subprocess.run([sys.executable, "-B", "-c", fr.harness_source("code", ["t.py"])], cwd=root, env=env,
                         capture_output=True, text=True, timeout=60)
    return fr.parse_runs(ran.stdout, ["t.py"])["t.py"]


@pytest.mark.parametrize("module", [BARE, GUARDED])
def test_a_module_that_reads_the_runs_files_when_imported_gives_a_pass_or_a_fail_on_the_assertion(tmp_path: Path, module: str) -> None:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "experiment.py").write_text(module, encoding="utf-8")
    passing = "import experiment\n\n\ndef test_a():\n    assert experiment.n_cells() == 0\n"
    failing = "import experiment\n\n\ndef test_a():\n    assert experiment.n_cells() == 5, 'five cells'\n"
    assert _run_finding_test(tmp_path, passing).status == "pass"
    got = _run_finding_test(tmp_path, failing)
    assert got.status == "fail" and "five cells" in got.detail
    assert not (tmp_path / "raw").exists() and not (tmp_path / "results").exists(), "no stand-in under the run's folders"


def test_the_real_files_of_the_run_are_used_when_they_exist_and_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text('{"cells": [1, 2, 3]}', encoding="utf-8")
    env = fr.run_environment(tmp_path)
    assert env["FI_TRIALS"] == "raw/trials.json" and env["FI_RAW_DIR"] == "raw"
    assert (tmp_path / "raw" / "trials.json").read_text(encoding="utf-8") == '{"cells": [1, 2, 3]}'
    assert env["FI_BEST_DESIGN"].startswith(".fi/finding_tests/_env/")
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "experiment.py").write_text(GUARDED, encoding="utf-8")
    ok = "import experiment\n\n\ndef test_a():\n    assert experiment.n_cells() == 3\n"
    assert _run_finding_test(tmp_path, ok).status == "pass"


def test_after_the_run_a_missing_file_is_no_stand_in_and_the_test_errors(tmp_path: Path) -> None:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "experiment.py").write_text(GUARDED, encoding="utf-8")
    ok = "import experiment\n\n\ndef test_a():\n    assert experiment.n_cells() == 0\n"
    assert fr.run_environment(tmp_path, stand_ins=False) == {}
    assert _run_finding_test(tmp_path, ok, stand_ins=False).status == "error"
    assert not (tmp_path / ".fi" / "finding_tests" / "_env").exists()
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text('{"cells": [1]}', encoding="utf-8")
    assert fr.run_environment(tmp_path, stand_ins=False) == {"FI_TRIALS": "raw/trials.json", "FI_RAW_DIR": "raw"}


PEAK_PLAN = {"protocol": {"metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}],
                          "grid": {"temperature": [300, 350], "method": ["plain", "tuned"]}}}
# a figure function that draws a declared largest with FI's helper, one panel for one method
DRAWS = ('import fi_extremes\n\n\nclass Ax:\n    def __init__(self):\n        self.n = 0\n\n'
         '    def plot(self, *a, **k):\n        self.n += 1\n        return [Line()]\n\n'
         '    def errorbar(self, *a, **k):\n        self.n += 1\n        return type("E", (), {"lines": [Line()]})()\n\n\n'
         'class Line:\n    def set_gid(self, g):\n        pass\n\n    def get_color(self):\n        return "k"\n\n\n'
         'def panel(metric, **where):\n    ax = Ax()\n    fi_extremes.draw(ax, metric, x="temperature", where=where or None)\n    return ax.n\n')


def _drawing_quest(root: Path, frozen: bool) -> None:
    """A study whose figure function draws a declared largest, with FI's helper beside it (as core/code_project.refresh
    puts it there with the study's files)."""
    from core import extremes

    (root / "code").mkdir(exist_ok=True)
    (root / "code" / "figures.py").write_text(DRAWS, encoding="utf-8")
    extremes.ensure_helper(root / "code", PEAK_PLAN["protocol"])
    if frozen:
        from core import frozen_protocol

        frozen_protocol.freeze(root, PEAK_PLAN["protocol"], approved_by="engine", source="test")


def test_before_the_run_fis_file_of_declared_extremes_holds_each_declared_result_with_no_value_yet(tmp_path: Path) -> None:
    """A finding test of a figure function that draws a declared largest, run before the run (the plan's protocol, not
    frozen yet): FI's helper (put beside the code with the study's files, core/code_project.refresh) draws nothing from
    the stand-in, as it would from a run that recorded no value, instead of raising because the stand-in names no result
    at all; a result the plan does not declare still raises."""
    _drawing_quest(tmp_path, frozen=False)
    plan = {"protocol": PEAK_PLAN["protocol"]}
    draws = "import figures\n\n\ndef test_a():\n    assert figures.panel('peak_yield', method='plain') == 0\n"
    assert _run_finding_test(tmp_path, draws, **plan).status == "pass"
    wrong = "import figures\n\n\ndef test_a():\n    figures.panel('not_declared')\n"
    got = _run_finding_test(tmp_path, wrong, **plan)
    assert got.status == "error" and "not_declared" in got.detail
    assert not (tmp_path / "raw").exists(), "no stand-in under the run's folders"
    # FI's own helper beside the code is not a script of the study's that runs something when imported
    assert fr.run_environment(tmp_path, **plan)["FI_EXTREMES"] == ".fi/finding_tests/_env/extremes.json"


def test_a_study_without_fis_files_beside_its_code_still_finds_fis_helper_in_a_test_before_the_run(tmp_path: Path) -> None:
    """A study whose code FI did not lay out as a project has no helper in code/ before its first analysis: a finding test
    of a module that imports it still runs, nothing is written into code/, and a module of the study's own with that name
    is the one imported."""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "figures.py").write_text(DRAWS, encoding="utf-8")
    plan = {"protocol": PEAK_PLAN["protocol"]}
    draws = "import figures\n\n\ndef test_a():\n    assert figures.panel('peak_yield', method='plain') == 0\n"
    got = _run_finding_test(tmp_path, draws, **plan)
    assert got.status == "pass", got.detail
    assert [p.name for p in (tmp_path / "code").glob("*.py")] == ["figures.py"]
    (tmp_path / "code" / "fi_extremes.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    own = "import fi_extremes\n\n\ndef test_a():\n    assert fi_extremes.helper() == 1\n"
    assert _run_finding_test(tmp_path, own, **plan).status == "pass"


def test_a_studys_own_module_of_the_helpers_name_is_never_replaced_and_a_stand_in_follows_the_plan(tmp_path: Path) -> None:
    """A test run never writes into code/ (a file of the study's that has the helper's name stays as it is); and a stand-in
    made for an earlier plan is replaced when the plan no longer declares the result, so a test cannot pass on a result
    the plan dropped."""
    _drawing_quest(tmp_path, frozen=False)
    own = "def helper():\n    return 1\n"
    (tmp_path / "code" / "fi_extremes.py").write_text(own, encoding="utf-8")
    fr.run_environment(tmp_path, protocol=PEAK_PLAN["protocol"])
    assert (tmp_path / "code" / "fi_extremes.py").read_text(encoding="utf-8") == own
    (tmp_path / "code" / "fi_extremes.py").unlink()
    fr.run_environment(tmp_path, protocol=PEAK_PLAN["protocol"])
    assert sorted(p.name for p in (tmp_path / "code").iterdir()) == ["figures.py"]
    stand = tmp_path / ".fi" / "finding_tests" / "_env" / "extremes.json"
    assert "peak_yield" in json.loads(stand.read_text(encoding="utf-8"))["metrics"]
    assert (stand.parent / "fi_extremes.py").is_file()
    dropped = {"protocol": {"metrics": [{"id": "peak_yield", "kind": "mean"}]}}
    fr.run_environment(tmp_path, **dropped)
    assert json.loads(stand.read_text(encoding="utf-8"))["metrics"] == {}
    got = _run_finding_test(tmp_path, "import fi_extremes\n\n\ndef test_a():\n    assert fi_extremes\n", **dropped)
    assert got.status != "pass" and "fi_extremes" in got.detail, "FI's helper went with the result it was there for"
    fr.run_environment(tmp_path, protocol=PEAK_PLAN["protocol"])
    assert (stand.parent / "fi_extremes.py").is_file()
    fr.run_environment(tmp_path, stand_ins=False, protocol=PEAK_PLAN["protocol"])
    assert not (stand.parent / "fi_extremes.py").exists(), "a test after the run gets only what the run has"
    fr.run_environment(tmp_path, protocol=PEAK_PLAN["protocol"])
    (tmp_path / "code" / "unsafe.py").write_text("print('run')\n", encoding="utf-8")
    assert fr.run_environment(tmp_path, **dropped) == {}
    assert not (stand.parent / "fi_extremes.py").exists(), "nor does one stay when the code gets no variables at all"


def test_with_the_runs_record_but_no_file_the_stand_in_is_fis_file_of_that_record_and_follows_it(tmp_path: Path) -> None:
    """The run's record is there and FI's file of it is not (a record written before FI wrote the file): the finding test
    gets FI's values of that record, written beside the other stand-ins and never under raw/, and an older stand-in
    is replaced."""
    from core import extremes

    _drawing_quest(tmp_path, frozen=True)
    stand = tmp_path / ".fi" / "finding_tests" / "_env" / "extremes.json"
    stand.parent.mkdir(parents=True)
    stand.write_text('{"metrics": {}}', encoding="utf-8")
    cells = [{"cell": {"temperature": t, "method": m}, "key": f"temperature={t},method={m}",
              "metrics": {"peak_yield": {"values": [1.0 + s, 1.5 + s], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.01, 0.01], "trials": [0, 1]}}}
             for m, s in (("plain", 0.0), ("tuned", 1.0)) for t in (300, 350)]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    env = fr.run_environment(tmp_path)
    assert env["FI_EXTREMES"] == ".fi/finding_tests/_env/extremes.json" and not (tmp_path / "raw" / "extremes.json").exists()
    assert json.loads(stand.read_text(encoding="utf-8")) == json.loads(json.dumps(
        extremes.document({"cells": cells}, PEAK_PLAN["protocol"]), default=str))
    draws = "import figures\n\n\ndef test_a():\n    assert figures.panel('peak_yield', method='plain') == 1\n"
    assert _run_finding_test(tmp_path, draws).status == "pass"
    # the run's own file, once it is there, is what the test gets
    extremes.write(tmp_path / "raw" / "trials.json", PEAK_PLAN["protocol"])
    assert fr.run_environment(tmp_path)["FI_EXTREMES"] == "raw/extremes.json"


def test_a_script_that_runs_its_analysis_when_imported_gets_no_run_files(tmp_path: Path) -> None:
    # importing it would run the analysis again in the quest folder and could rewrite the run's results
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text('{"cells": [1]}', encoding="utf-8")
    (tmp_path / "code").mkdir()
    for module in (LOADS, GUARDED + "main_result = n_cells()\n", GUARDED.replace("if __name__", "print(1)\nif __name__")):
        (tmp_path / "code" / "experiment.py").write_text(module, encoding="utf-8")
        assert fr.run_environment(tmp_path) == {} and fr.run_environment(tmp_path, stand_ins=False) == {}
    (tmp_path / "code" / "experiment.py").write_text(GUARDED, encoding="utf-8")
    assert fr.run_environment(tmp_path, stand_ins=False)["FI_TRIALS"] == "raw/trials.json"
    (tmp_path / "code" / "experiment.py").write_text("def f(:\n", encoding="utf-8")
    assert fr.run_environment(tmp_path) == {}, "a file that does not parse is not known to run nothing"
GUARDED_SCRIPT = """import math


def main():
    return math.sqrt(helper(4))


if __name__ == "__main__":
    main()
"""

def _runs_without_name_error(tmp_path: Path, code: str) -> None:
    import runpy

    path = tmp_path / "script_under_test.py"
    path.write_text(code, encoding="utf-8")
    runpy.run_path(str(path), run_name="__main__")  # a NameError here is the failure


def test_a_helper_a_reply_adds_goes_before_the_main_block_so_running_the_script_finds_it(tmp_path: Path) -> None:
    reply = "```python\ndef main():\n    return helper(4) + 1\n\n\ndef helper(x):\n    return x * 2\n```"
    new, replaced, why = fr.splice(GUARDED_SCRIPT, reply, scope={"main"})
    assert why == "" and new is not None and replaced == ["main", "helper"]
    assert new.index("def helper") < new.index('if __name__ == "__main__":')
    _runs_without_name_error(tmp_path, new)


def test_a_file_without_a_main_block_still_gets_the_helper_at_the_end() -> None:
    old = "def main():\n    return 1\n"
    new, _, why = fr.splice(old, "def main():\n    return helper()\n\n\ndef helper():\n    return 2\n", scope={"main"})
    assert why == "" and new == "def main():\n    return helper()\n\n\ndef helper():\n    return 2\n"


def test_a_repair_cannot_add_a_star_import_but_may_add_an_ordinary_import() -> None:
    old = "import os\nX = 1\n\n\ndef f():\n    return X\n"
    assert fr.frame_changes(old, old + "\nfrom numpy import *\n")
    assert fr.frame_changes(old, old + "\nfrom os.path import *\n")
    assert fr.frame_changes(old, old + "\nimport math\n") == []
    assert fr.frame_changes(old, old + "\nfrom math import sqrt\n") == []
    assert fr.frame_changes(old, old + "\ny = (z := 3)\n")
    new, _, why = fr.splice(old, "from numpy import *\nimport math\n\n\ndef f():\n    return math.sqrt(X)\n", scope={"f"})
    assert why == "" and "import math" in new and "import *" not in new



# --- placing a reply: form faults, failed calls, changes outside the finding -------------------------------------------


def test_a_function_only_reply_to_a_finding_that_names_no_function_is_spliced_and_judged_by_its_test(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1", "function": ""}], {"code:test": [_block(FAILING)], "code:repair": [_block(GOOD)]})
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "fixed" and [r["outcome"] for r in issue["repairs"]] == ["accepted"]
    text = (run.code / "spring.py").read_text(encoding="utf-8")
    assert "m * w / c + 0.5" in text and "def damping" in text and "def helper" in text


def test_a_whole_file_without_its_file_line_is_placed_by_its_functions(tmp_path: Path) -> None:
    reply = "Here is the corrected file.\n\n" + _block(SOURCE.replace("return m * w / c", "return m * w / c + 0.5")) + "\nDone."
    run = Run(tmp_path, [{"id": "F-1", "function": ""}], {"code:test": [_block(FAILING)], "code:repair": [reply]})
    assert run.go() == ["spring.py"]
    assert run.record["issues"]["F-1"]["outcome"] == "fixed"
    assert run.record["repair_calls"] == 1, "functions sent back unchanged do not count toward the limit"


def test_a_reply_that_cannot_be_placed_is_asked_once_more_inside_the_same_request(tmp_path: Path) -> None:
    prose = "The factor should include the half; change the return line."
    run = Run(tmp_path, [{"id": "F-1", "function": ""}],
              {"code:test": [_block(FAILING)], "code:repair": [prose, _block(GOOD)]})
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert [(w, k) for w, k, _n in run.asked] == [("code", "test"), ("code", "repair"), ("code", "repair")]
    assert run.record["finding_calls"] == 2 and run.record["repair_calls"] == 1 and issue["calls"]["repair"] == 1
    assert [r["outcome"] for r in issue["repairs"]] == ["accepted"] and issue["repairs"][0]["form"]
    assert "FI could not use your last reply" in run.prompts[2] and "# file: spring.py" in run.prompts[2]


def test_a_second_reply_that_cannot_be_placed_is_the_answer_of_that_request(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1", "function": ""}],
              {"code:test": [_block(FAILING)], "code:repair": ["no code"] * 2 + [_block(GOOD)]})
    assert run.go() == ["spring.py"]
    repairs = run.record["issues"]["F-1"]["repairs"]
    assert [r["outcome"] for r in repairs] == ["rejected", "accepted"]
    assert repairs[0]["why"].startswith("twice the reply could not be placed")
    assert run.record["repair_calls"] == 2 and len(run.asked) == 4


def test_module_statements_in_a_reply_without_the_whole_file_are_never_spliced_silently(tmp_path: Path) -> None:
    base = "SCALE = 2.0\n\n" + SOURCE
    fixed = "def quality(m, w, c):\n    return m * w / c * SCALE / 4 + 0.5\n"
    run = Run(tmp_path, [{"id": "F-1", "function": "", "quantity": "SCALE"}], {})
    (run.code / "spring.py").write_text(base, encoding="utf-8")
    whole = "# file: spring.py\n" + base.replace("SCALE = 2.0", "SCALE = 4.0").replace(
        "return m * w / c", "return m * w / c * SCALE / 4 + 0.5")
    run.replies = {"code:test": [_block(FAILING)], "code:repair": [_block("SCALE = 4.0\n\n" + fixed), _block(whole)]}
    assert run.go() == ["spring.py"]
    issue = run.record["issues"]["F-1"]
    assert "statements outside functions" in issue["repairs"][0]["form"] and "SCALE = 4.0" in issue["repairs"][0]["form"]
    assert "SCALE = 4.0" in (run.code / "spring.py").read_text(encoding="utf-8"), "the value it speaks of, judged in the whole file"
    assert run.record["repair_calls"] == 1


def test_a_failed_call_gives_its_request_back_and_leaves_the_finding_open(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)]})
    calls = []

    async def ask(prompt: str, who: str, kind: str) -> str:
        calls.append(kind)
        if kind == "repair":
            raise RuntimeError("the provider gave no answer")
        return _block(FAILING)

    run.env.ask = ask
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "open" and issue["not_asked"]["kind"] == "repair"
    assert [r["outcome"] for r in issue["repairs"]] == ["not asked"]
    assert calls == ["test", "repair"], "no more requests for this finding go to a model that does not answer"
    assert run.record["finding_calls"] == 1 and run.record["repair_calls"] == 0 and issue["calls"]["repair"] == 0


def test_a_failed_call_for_a_test_leaves_the_finding_open_and_spends_nothing(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1"}], {})

    async def ask(prompt: str, who: str, kind: str) -> str:
        raise RuntimeError("the provider gave no answer")

    run.env.ask = ask
    assert run.go() == []
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "open" and issue["demonstrated"] is None and issue["not_asked"]["kind"] == "test"
    assert int(run.record.get("finding_calls") or 0) == 0 and issue["calls"]["test"] == 0
    # a caller that asks for the test alone (the evidence gate) is told it was not asked, never "not demonstrated"
    with pytest.raises(fr.NotAsked):
        asyncio.run(fr.demonstrate(run.env, issue, "spring.py"))
    assert issue["outcome"] == "open"


def test_a_failed_call_in_the_second_ask_of_a_request_gives_the_request_back(tmp_path: Path) -> None:
    run = Run(tmp_path, [{"id": "F-1", "function": ""}], {"code:test": [_block(FAILING)]})
    seen = []

    async def ask(prompt: str, who: str, kind: str) -> str:
        seen.append(kind)
        if kind == "test":
            return _block(FAILING)
        if seen.count("repair") == 1:
            return "no code at all"
        raise RuntimeError("the provider gave no answer")

    run.env.ask = ask
    run.go()
    issue = run.record["issues"]["F-1"]
    assert issue["outcome"] == "open" and [r["outcome"] for r in issue["repairs"]] == ["not asked"]
    assert run.record["repair_calls"] == 0 and issue["calls"]["repair"] == 0


def test_an_unrelated_function_in_a_reply_is_put_back_and_named(tmp_path: Path) -> None:
    reply = _block(GOOD + "\n\ndef helper(x):\n    return x * 100\n")
    run = Run(tmp_path, [{"id": "F-1"}], {"code:test": [_block(FAILING)], "code:repair": [reply]})
    assert run.go() == ["spring.py"]
    repair = run.record["issues"]["F-1"]["repairs"][0]
    assert repair["outcome"] == "accepted" and repair["outside_scope"] == ["`helper`"]
    assert "return x\n" in (run.code / "spring.py").read_text(encoding="utf-8")


def test_a_repair_that_needed_what_was_put_back_fails_its_test_and_the_next_ask_names_it(tmp_path: Path) -> None:
    base = "SCALE = 2.0\nOFFSET = 1.0\n\n" + SOURCE
    test = "import spring\n\ndef test_q():\n    assert spring.quality(2, 3, 2) == 3.5, 'the offset is wrong'\n"
    needs = base.replace("OFFSET = 1.0", "OFFSET = 1.5").replace("return m * w / c", "return m * w / c + OFFSET - 1.0")
    run = Run(tmp_path, [{"id": "F-1", "function": "", "quantity": "SCALE"}], {})
    (run.code / "spring.py").write_text(base, encoding="utf-8")
    run.replies = {"code:test": [_block(test)], "code:repair": [_block("# file: spring.py\n" + needs)] * 4}
    run.go()
    repairs = run.record["issues"]["F-1"]["repairs"]
    assert repairs[0]["outcome"] == "rejected" and "own test still fails" in repairs[0]["why"]
    assert "FI put back what the finding does not cover" in repairs[0]["why"] and "OFFSET" in repairs[0]["why"]
    assert "FI put back what the finding does not cover" in run.prompts[2]
    assert "OFFSET = 1.0" in (run.code / "spring.py").read_text(encoding="utf-8")


def test_put_back_keeps_what_the_finding_covers_and_never_takes_a_statement_out() -> None:
    base = "import math\n\nSCALE = 2.0\nOFFSET = 1.0\n\n" + SOURCE
    issue = {"function": "", "quantity": "SCALE"}
    new = base.replace("OFFSET = 1.0\n", "").replace("return m * w / c", "return m * w / c + 0.5") + "\nEXTRA = 3\n"
    kept, why = fr.put_back_outside(base, new, issue)
    assert kept is not None and "OFFSET = 1.0" in kept and "EXTRA" not in kept and "+ 0.5" in kept
    assert why and "does not speak of" in why
    assert fr.outside_scope(base, kept, issue) == ""
    # nothing within the finding left: refused as a whole, with the reason of the whole
    only_outside = base.replace("OFFSET = 1.0", "OFFSET = 9.0")
    assert fr.put_back_outside(base, only_outside, issue) == (None, fr.outside_scope(base, only_outside, issue))
    # a reply within the finding is kept as it is
    within = base.replace("SCALE = 2.0", "SCALE = 3.0")
    assert fr.put_back_outside(base, within, issue) == (within, "")


def test_the_splice_reports_what_it_leaves_out_and_why_a_reply_cannot_be_placed() -> None:
    source = "import math\n\nTHRESHOLD = 0.5\n\n\ndef quality(m, w, c):\n    return m * w / c\n"
    left: list[str] = []
    reply = _block("import math\nimport os\n\nTHRESHOLD = 0.5\nLIMIT = 3\n\n\ndef quality(m, w, c):\n    return 1\n")
    new, _names, why = fr.splice(source, reply, {"quality"}, [], unspliced=left)
    assert why == "" and new is not None and left == ["line 5: `LIMIT = 3`"], "a statement the file has as it is is no change"
    form: list[str] = []
    assert fr.splice(source, "change the return line", {"quality"}, form=form)[0] is None
    assert form == ["the reply held no function"]
    form = []
    assert fr.splice(source, _block("def quality(m, w, c:\n    return 1\n"), {"quality"}, form=form)[0] is None
    assert form and form[0].startswith("the reply is not valid Python")
    form = []
    assert fr.splice(source, _block("def damping(m, k, c):\n    return 0\n"), {"quality"}, form=form)[0] is None
    assert form == []


def test_a_fault_a_syntax_error_hid_is_not_one_the_repair_added(tmp_path: Path) -> None:
    """A static check reads nothing in a file Python cannot read, so the first repair that mends it seemed to add the faults
    the file had all along."""
    import ast

    broken = SOURCE.rstrip("\n") + "\n\n\ndef spare(x):\n    return x +\n\n\ndef other():\n    return hidden_name\n"
    whole = broken.replace("return x +", "return x")
    # the test reads the function out of the text, for the file cannot be imported
    shown = ("import pathlib\nimport re\nimport sys\n\n\ndef test_quality():\n"
             "    path = next(p for p in (pathlib.Path(d) / 'spring.py' for d in sys.path) if p.is_file())\n"
             "    text = path.read_text(encoding='utf-8')\n    names = {}\n"
             "    exec(re.search(r'def quality.*?(?=\\n\\n|\\Z)', text, re.S).group(0), names)\n"
             "    assert names['quality'](2, 3, 2) == 3.5, 'the factor is wrong'\n")
    fixed = whole.replace(_quality_of(SOURCE), GOOD.rstrip("\n"))
    for extra, outcome in (("", "fixed"), ("\n\ndef more():\n    return hidden_name\n", "gave up")):
        root = tmp_path / outcome.replace(" ", "")
        run = Run(root, [{"id": "F-1", "function": ""}], {"code:test": [_block(shown)],
                                                         "code:repair": [_block("# file: spring.py\n" + fixed + extra)] * 4})
        (run.code / "spring.py").write_text(broken, encoding="utf-8")

        def static(run: Run = run) -> dict[str, int]:
            text = (run.code / "spring.py").read_text(encoding="utf-8")
            try:
                ast.parse(text)
            except SyntaxError:
                return {"undefined_names": 0}
            return {"undefined_names": text.count("return hidden_name")}

        run.env.static = static
        run.go()
        issue = run.record["issues"]["F-1"]
        assert (issue["outcome"] == "fixed") is (outcome == "fixed") and issue["repairs"], issue
        if extra:
            assert "undefined_names" in issue["repairs"][0]["why"]


def _quality_of(source: str) -> str:
    import ast

    return next(ast.get_source_segment(source, n) or "" for n in ast.parse(source).body if getattr(n, "name", "") == "quality")


ROOT_FINDER = """def root(level):
    if level == 7:
        raise ValueError('no crossing at this level')
    if level == 8:
        return {}['nothing']
    if level == 9:
        return -1.0
    if level == 6:
        raise ValueError('no crossing at ' + nowhere)
    if level == 5:
        raise AssertionError('no crossing at this level')
    if level == 3:
        raise refusal(level)
    return level / 2


def inside(level):
    return root(level) + 1


def refusal(level):
    return ValueError('no crossing at level ' + str(level))
"""


@pytest.mark.parametrize("call, status", [
    ("root, 4", "pass"),  # a value that is right
    ("root, 7", "pass"),  # the study refuses the case with a `raise` of its own
    ("inside, 7", "pass"),  # so does a function it calls
    ("root, 9", "fail"),  # a wrong value is still a failed assertion
    ("root, 5", "pass"),  # whatever the type of the error it raises
    ("root, 3", "pass"),  # or the function that makes it
    ("root, 8", "error"),  # any other error is still a crash
    ("root, 6", "error"),  # so is one met while the study's own error was being written
    ("root, 4, 5", "error"),  # and so is a call that does not fit the function
])
def test_a_test_may_let_the_study_refuse_a_case_and_nothing_else(tmp_path: Path, call: str, status: str) -> None:
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "study.py").write_text(ROOT_FINDER, encoding="utf-8")
    test = f"from study import root, inside\n\n\ndef test_a():\n    v = given({call})\n    assert v is None or v > 0, 'below zero'\n"
    got = _run_finding_test(tmp_path, test)
    assert got.status == status, got.detail
