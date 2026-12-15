"""A function whose two versions differ is first checked against the plan's known-answer checks, run once with each version
(core/second_impl.py ``SecondImpl._known_value``): the judge is not asked when only the first version meets a known value."""

from __future__ import annotations

import asyncio
import json
import string
import subprocess
import sys
from pathlib import Path

import pytest

from core import function_steps as fs
from core import plan_steps
from core import second_impl as si

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = {"write": string.Template((ROOT / "agents" / "second_impl_write.md").read_text(encoding="utf-8")),
           "adjudicate": string.Template((ROOT / "agents" / "second_impl_adjudicate.md").read_text(encoding="utf-8"))}

# A made-up topic: the spin rate of a wheel from the time of one turn, rate = 2 pi / turn time.
RIGHT = '''# S1
def spin_rate(turn_time):
    """Spin rate from the time of one turn."""
    return 6.283185 / turn_time
'''
WRONG = RIGHT.replace("6.283185 / turn_time", "6.283185 * turn_time")  # the description's symbol was misread
RIGHT_REF = "def spin_rate(turn_time):\n    return 6.283185 / turn_time\n"
WRONG_REF = "def spin_rate(turn_time):\n    return 6.283185 * turn_time\n"
SIG = "def spin_rate(turn_time):"
SIMULATE = '''from pkg import model


def run_cell(cell):
    return {"rate": model.spin_rate(cell["turn_time"]), "other": 3.0 * cell["turn_time"]}
'''


def protocol(measure: str = "rate", tolerance: float = 0.0005, expected: float = 3.1415925) -> dict:
    step = {"id": "S1", "name": "spin rate", "does": "rate = 2 pi divided by the turn time",
            "inputs": {"turn_time": "s, time of one turn of the wheel"}, "output": "spin rate in rad per s", "uses": [],
            "source": "textbook", "example": {"inputs": {"turn_time": 2.0}, "expected_formula": "6.283185 / turn_time"}}
    return {"model": {"summary": "spin", "equations": [{"id": "E1", "formula": "w = 2 pi / T", "role": "analyses"}],
                      "steps": [step]},
            "oracles": [{"name": "known_rate", "kind": "published_value", "case": {"turn_time": 2.0}, "measure": measure,
                         "expected": expected, "tolerance": tolerance}]}


def spec_for(proto: dict) -> fs.Spec:
    card = plan_steps.parse(proto)[0][0]
    return fs.Spec(name="spin_rate", signature=SIG, purpose="spin rate", equation="S1", kind=fs.STEP, card=card)


class Fake:
    def __init__(self, write=(), adjudicate=()):
        self.replies = {"second_impl": list(write), "second_impl.adjudicate": list(adjudicate)}
        self.prompts: list[str] = []

    async def chat(self, node, messages):
        self.prompts.append(node)
        queue = self.replies[node]
        if not queue:
            raise AssertionError(f"unexpected request to {node}")
        return queue.pop(0)


def make_quest(tmp_path: Path, main: str) -> Path:
    root = tmp_path / "quest"
    (root / "code" / "pkg").mkdir(parents=True)
    (root / "code" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "code" / "pkg" / "model.py").write_text(main, encoding="utf-8")
    (root / "code" / "simulate.py").write_text(SIMULATE, encoding="utf-8")
    return root


def make_run(root: Path):
    async def run(argv):
        def go():
            p = subprocess.run([sys.executable, "-B", *argv], cwd=root, capture_output=True, text=True, timeout=120)
            return p.returncode, p.stdout, p.stderr
        return await asyncio.to_thread(go)
    return run


def run_it(tmp_path: Path, fake: Fake, *, main: str, proto: dict | None = None, repair=None):
    proto = proto or protocol()
    root = make_quest(tmp_path, main)
    sent: list[str] = []

    async def no_repair(name, problem, cases):
        sent.append(name)
        if repair is None:
            raise AssertionError("repair_main must not be called")
        return await repair(root)

    async def passes(name):
        return True

    s = si.SecondImpl(quest_root=root, package="pkg", specs=[spec_for(proto)], protocol=proto, prompts=PROMPTS, chat=fake.chat,
                      run=make_run(root), repair_main=no_repair, still_passes=passes)
    return root, asyncio.run(s.run_all()), sent


def verdict(v: str) -> str:
    return json.dumps({"verdict": v, "reason": "r"})


def fenced(code: str) -> str:
    return "```python\n" + code + "\n```"


def test_a_first_version_that_meets_the_known_value_is_kept_and_the_judge_is_not_asked(tmp_path):
    fake = Fake(write=[fenced(WRONG_REF)])  # no judge reply queued: a request to the judge fails the test
    root, rec, sent = run_it(tmp_path, fake, main=RIGHT)
    e = rec["functions"]["spin_rate"]
    assert fake.prompts == ["second_impl"], "only the second version was asked for"
    assert e["status"] == si.UNRESOLVED and e["known_value"] is True and not sent
    assert "meets the source's known value `known_rate` and the second version does not" in e["limitation"]
    assert "the study's version is kept" in e["limitation"]
    assert (root / "code" / "pkg" / "model.py").read_text(encoding="utf-8") == RIGHT
    assert e["known_value_checks"] == [{"check": "known_rate", "first_meets": True, "second_meets": False}]


def test_a_first_version_that_fails_the_known_value_still_goes_to_the_judge(tmp_path):
    fake = Fake(write=[fenced(RIGHT_REF)], adjudicate=[verdict("main_wrong")])

    async def repair(root):
        (root / "code" / "pkg" / "model.py").write_text(RIGHT, encoding="utf-8")
        return True

    root, rec, sent = run_it(tmp_path, fake, main=WRONG, repair=repair)
    e = rec["functions"]["spin_rate"]
    assert fake.prompts.count("second_impl.adjudicate") == 1 and sent == ["spin_rate"]
    assert e["status"] == si.AGREE and not e.get("known_value")


def test_a_known_value_both_versions_meet_does_not_decide(tmp_path):
    fake = Fake(write=[fenced(WRONG_REF)], adjudicate=[verdict("card_ambiguous")])
    root, rec, sent = run_it(tmp_path, fake, main=RIGHT, proto=protocol(expected=1.0, tolerance=100.0))
    e = rec["functions"]["spin_rate"]
    assert fake.prompts.count("second_impl.adjudicate") == 1
    assert e["status"] == si.UNRESOLVED and not e.get("known_value")


def test_no_check_that_the_function_reaches_leaves_the_judge_to_decide(tmp_path):
    fake = Fake(write=[fenced(WRONG_REF)], adjudicate=[verdict("card_ambiguous")])
    root, rec, sent = run_it(tmp_path, fake, main=RIGHT, proto=protocol(measure="other", expected=6.0, tolerance=0.01))
    e = rec["functions"]["spin_rate"]
    assert fake.prompts.count("second_impl.adjudicate") == 1
    assert e["status"] == si.UNRESOLVED and not e.get("known_value")


def test_a_check_with_no_tolerance_or_a_mean_over_trials_is_not_used(tmp_path):
    proto = protocol()
    proto["oracles"].append({"name": "no_limit", "kind": "published_value", "case": {"turn_time": 2.0}, "measure": "rate",
                             "expected": 0.3})
    proto["oracles"].append({"name": "averaged", "kind": "published_value", "case": {"turn_time": 2.0},
                             "measure": "mean(rate)", "expected": 0.3, "tolerance": 0.1})
    proto["oracles"].append({"name": "twin", "kind": "second_implementation", "case": {"turn_time": 2.0}, "measure": "rate",
                             "expected": 0.3, "tolerance": 0.1})
    root = make_quest(tmp_path, RIGHT)
    s = si.SecondImpl(quest_root=root, package="pkg", specs=[spec_for(proto)], protocol=proto, prompts=PROMPTS,
                      chat=Fake().chat, run=make_run(root), repair_main=None, still_passes=None)
    assert [c[0] for c in s._known_checks()] == ["known_rate"]


def test_a_study_without_its_own_file_is_left_to_the_judge(tmp_path):
    fake = Fake(write=[fenced(WRONG_REF)], adjudicate=[verdict("card_ambiguous")])
    proto = protocol()
    root = make_quest(tmp_path, RIGHT)
    (root / "code" / "simulate.py").unlink()

    async def passes(name):
        return True

    s = si.SecondImpl(quest_root=root, package="pkg", specs=[spec_for(proto)], protocol=proto, prompts=PROMPTS, chat=fake.chat,
                      run=make_run(root), repair_main=None, still_passes=passes)
    rec = asyncio.run(s.run_all())
    assert fake.prompts.count("second_impl.adjudicate") == 1
    assert rec["functions"]["spin_rate"]["status"] == si.UNRESOLVED


def test_the_harness_runs_the_study_with_the_function_replaced_by_the_file(tmp_path):
    root = make_quest(tmp_path, RIGHT)
    (root / ".fi" / "second_impl").mkdir(parents=True)
    (root / ".fi" / "second_impl" / "spin_rate.py").write_text(WRONG_REF, encoding="utf-8")
    from core import trial_runner as tr

    (root / tr.HARNESS_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / tr.HARNESS_PATH).write_text(tr.HARNESS_SOURCE, encoding="utf-8")

    async def both():
        plain = await si._run_instrumented(make_run(root), root, "pkg", [], {"turn_time": 2.0}, "plain", deterministic=True,
                                           in_each_run=None, thresholds=None, kind="check")
        replaced = await si._run_instrumented(
            make_run(root), root, "pkg", [], {"turn_time": 2.0}, "swapped", deterministic=True, in_each_run=None,
            thresholds=None, kind="check",
            replace={"name": "spin_rate", "path": ".fi/second_impl/spin_rate.py", "uses": [], "own": {}})
        return plain, replaced

    plain, replaced = asyncio.run(both())
    assert plain["row"]["values"]["rate"] == 6.283185 / 2.0
    assert replaced["row"]["values"]["rate"] == 6.283185 * 2.0
    assert replaced["row"]["values"]["other"] == plain["row"]["values"]["other"]


def test_a_second_version_that_fails_on_the_check_leaves_the_judge_to_decide(tmp_path):
    crashing = "def spin_rate(turn_time):\n    raise ValueError('outside the description')\n"
    fake = Fake(write=[fenced(crashing)], adjudicate=[verdict("card_ambiguous")])
    root, rec, sent = run_it(tmp_path, fake, main=RIGHT)
    assert fake.prompts.count("second_impl.adjudicate") == 1
    assert not rec["functions"]["spin_rate"].get("known_value")


def test_a_check_the_first_version_gives_no_number_for_but_the_second_meets_leaves_the_judge_to_decide(tmp_path):
    """A check that goes the second version's way counts even when the first gives no number there: the first is not kept
    on another check alone."""
    gaps = RIGHT.replace("return 6.283185 / turn_time", "return 6.283185 / turn_time if turn_time < 2.5 else float('nan')")
    proto = protocol()
    proto["oracles"].append({"name": "other_rate", "kind": "published_value", "case": {"turn_time": 3.0}, "measure": "rate",
                             "expected": 18.849555, "tolerance": 0.001})
    fake = Fake(write=[fenced(WRONG_REF)], adjudicate=[verdict("card_ambiguous")])
    root, rec, sent = run_it(tmp_path, fake, main=gaps, proto=proto)
    e = rec["functions"]["spin_rate"]
    assert "second_impl.adjudicate" in fake.prompts and not e.get("known_value") and not sent


def test_the_known_answer_runs_are_given_the_time_left_of_the_pass(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path, RIGHT)
    real = make_run(root)
    limits: list = []

    async def run(argv, limit_s=None):
        if argv[0] != "-c":  # a run of the study through FI's harness, not the comparison
            limits.append(limit_s)
        return await real(argv)

    async def passes(name):
        return True

    async def no_repair(name, problem, cases):
        raise AssertionError("repair_main must not be called")

    fake = Fake(write=[fenced(WRONG_REF)])
    s = si.SecondImpl(quest_root=root, package="pkg", specs=[spec_for(proto)], protocol=proto, prompts=PROMPTS,
                      chat=fake.chat, run=run, repair_main=no_repair, still_passes=passes, time_budget_s=1000.0)
    rec = asyncio.run(s.run_all())
    assert rec["functions"]["spin_rate"].get("known_value"), "the known-answer check was made"
    assert limits and all(x is not None and 0 < x <= min(1000.0, si.KNOWN_VALUE_BUDGET_S) for x in limits), limits


# --- the time given to the known-answer runs runs out part way ------------------------------------------------------------


class _Clock:
    """``time`` as second_impl reads it, moved on by ``ahead`` seconds."""

    def __init__(self) -> None:
        import time as _real

        self._real, self.ahead = _real, 0.0

    def monotonic(self) -> float:
        return self._real.monotonic() + self.ahead


def two_checks() -> dict:
    proto = protocol()
    proto["oracles"].append({"name": "other_rate", "kind": "published_value", "case": {"turn_time": 3.0}, "measure": "rate",
                             "expected": 2.094395, "tolerance": 0.001})
    return proto


def run_with_clock(tmp_path, monkeypatch, fake, *, main, after_runs: int, no_row: bool = False, how: str = "late",
                   time_budget_s: float | None = None):
    """The step with the plan's two known-answer checks. After ``after_runs`` runs of the study, ``how`` the time given
    to them ends: ``late`` (the next run ends after it), ``limit`` (the next run is stopped at the limit it is given and
    gives no row), ``spent`` (the run just made leaves less than a second, so no next run can start); or, with
    ``no_row``, the next run gives no row while time is left."""
    clock = _Clock()
    monkeypatch.setattr(si, "time", clock)
    proto = two_checks()
    root = make_quest(tmp_path, main)
    real = make_run(root)
    made = {"n": 0}

    async def run(argv, limit_s=None):
        if argv[0] == "-c":
            return await real(argv)
        made["n"] += 1  # a run of the study through FI's harness
        if how == "spent" and made["n"] == after_runs:
            end = clock.monotonic() + limit_s  # the end of the time given to these runs
            out = await real(argv)
            clock.ahead += end - 0.5 - clock.monotonic()
            return out
        if made["n"] > after_runs:
            if no_row:
                return 1, "", "no record"
            if how == "limit":
                clock.ahead += limit_s + 0.01  # stopped at its limit
                return 1, "", "stopped at the limit"
            clock.ahead = 10 * si.KNOWN_VALUE_BUDGET_S  # this run ends after the time given
        return await real(argv)

    async def no_repair(name, problem, cases):
        raise AssertionError("repair_main must not be called")

    async def passes(name):
        return True

    s = si.SecondImpl(quest_root=root, package="pkg", specs=[spec_for(proto)], protocol=proto, prompts=PROMPTS,
                      chat=fake.chat, run=run, repair_main=no_repair, still_passes=passes, time_budget_s=time_budget_s)
    return root, asyncio.run(s.run_all())


def table_row(root: Path) -> str:
    """The function's row of QUALITY.md's problems table (cut at 220 characters)."""
    from core import quality_report as qr

    return json.dumps([r for r in qr._code_problems(qr._Quest(root)) if "second version" in json.dumps(r)])


def paper_items(root: Path) -> list:
    from core import paper_facts as pf

    return [i for i in pf.required_items(root) if i.kind == pf.SECOND_VERSION]


def test_a_first_version_kept_by_a_check_compared_before_the_time_ran_out_stays_kept(tmp_path, monkeypatch):
    fake = Fake(write=[fenced(WRONG_REF)])  # no judge reply queued: a request to the judge fails the test
    root, rec = run_with_clock(tmp_path, monkeypatch, fake, main=RIGHT, after_runs=2)
    e = rec["functions"]["spin_rate"]
    assert fake.prompts == ["second_impl"], "the judge is not asked"
    assert e["status"] == si.UNRESOLVED and e["known_value"] is True
    assert "1 of 2 known-answer checks were not compared in the time given" in e["limitation"]
    assert e["known_value_checks"] == [{"check": "known_rate", "first_meets": True, "second_meets": False}]
    # The cut run was the study's own version's, and the record and the sentence say so.
    assert e["known_value_cut"] == {"check": "other_rate", "version": "first"}
    assert "the study's version did not finish `other_rate` in the time given" in e["limitation"]
    # Cut at the cap of these runs, not by the study's time: final, never compared again for time.
    assert not e.get("time_cut")
    # A check left out could have favoured the second version: the qualifier fits QUALITY.md's table row, and the paper
    # says that two versions differ.
    assert "were not compared in the time given" in table_row(root) and "did not finish" in table_row(root)
    assert len(paper_items(root)) == 1


def test_a_first_version_kept_on_every_check_is_left_out_of_the_paper(tmp_path):
    """The other way round: every check was compared and none favours the second version."""
    fake = Fake(write=[fenced(WRONG_REF)])
    root, rec, sent = run_it(tmp_path, fake, main=RIGHT, proto=two_checks())
    e = rec["functions"]["spin_rate"]
    assert e["known_value"] is True and not e.get("known_value_left_out") and paper_items(root) == []


@pytest.mark.parametrize("how", ["limit", "spent"])
def test_a_run_stopped_at_its_limit_or_no_time_to_start_one_keeps_what_was_compared(tmp_path, monkeypatch, how):
    fake = Fake(write=[fenced(WRONG_REF)])
    root, rec = run_with_clock(tmp_path, monkeypatch, fake, main=RIGHT, after_runs=2, how=how)
    e = rec["functions"]["spin_rate"]
    assert fake.prompts == ["second_impl"] and e["status"] == si.UNRESOLVED and e["known_value"] is True
    assert "1 of 2 known-answer checks were not compared in the time given" in e["limitation"]
    if how == "limit":
        assert e["known_value_cut"] == {"check": "other_rate", "version": "first"}
    else:  # no run was made, so none was cut and the study's version is not said to have failed to finish
        assert "known_value_cut" not in e and "did not finish" not in e["limitation"]


def test_a_check_the_study_s_version_gave_no_number_for_before_the_cut_is_recorded_and_said(tmp_path, monkeypatch):
    """Check 1 favours the first version; on check 2 the first version gives no number and the second's run is cut."""
    gaps = RIGHT.replace("return 6.283185 / turn_time", "return 6.283185 / turn_time if turn_time < 2.5 else float('nan')")
    fake = Fake(write=[fenced(WRONG_REF)])
    root, rec = run_with_clock(tmp_path, monkeypatch, fake, main=gaps, after_runs=3)
    e = rec["functions"]["spin_rate"]
    assert fake.prompts == ["second_impl"] and e["status"] == si.UNRESOLVED and e["known_value"] is True
    assert e["known_value_first_none"] == ["other_rate"]
    assert e["known_value_cut"] == {"check": "other_rate", "version": "second"}
    assert "the study's version gave no number for `other_rate`" in e["limitation"]
    assert "did not finish" not in e["limitation"]


def test_a_keep_cut_short_by_the_study_s_own_time_is_compared_again_by_a_pass_with_the_time(tmp_path, monkeypatch):
    """The pass's own budget (less than the cap of these runs) ran out part way: the first version is kept for now, and a
    later pass with the time compares every check."""
    fake = Fake(write=[fenced(WRONG_REF)])
    root, rec = run_with_clock(tmp_path, monkeypatch, fake, main=RIGHT, after_runs=2,
                               time_budget_s=si.KNOWN_VALUE_BUDGET_S / 2)
    e = rec["functions"]["spin_rate"]
    assert fake.prompts == ["second_impl"] and e["status"] == si.UNRESOLVED and e["known_value"] is True
    assert e.get("time_cut") is True and e["known_value_left_out"] == 1
    monkeypatch.setattr(si, "time", _Clock())  # the clock as it is
    proto, later = two_checks(), Fake()

    async def no_repair(name, problem, cases):
        raise AssertionError("repair_main must not be called")

    async def passes(name):
        return True

    s = si.SecondImpl(quest_root=root, package="pkg", specs=[spec_for(proto)], protocol=proto, prompts=PROMPTS,
                      chat=later.chat, run=make_run(root), repair_main=no_repair, still_passes=passes)
    e2 = asyncio.run(s.run_all())["functions"]["spin_rate"]
    assert later.prompts == [], "the second version is reused and the judge is not asked"
    assert e2["status"] == si.UNRESOLVED and e2["known_value"] is True and not e2.get("time_cut")
    assert [c["check"] for c in e2["known_value_checks"]] == ["known_rate", "other_rate"]
    assert "not compared" not in e2["limitation"] and paper_items(root) == []


def test_a_check_that_favours_the_second_version_before_the_time_ran_out_leaves_the_judge_to_decide(tmp_path, monkeypatch):
    fake = Fake(write=[fenced(RIGHT_REF)], adjudicate=[verdict("card_ambiguous")])
    root, rec = run_with_clock(tmp_path, monkeypatch, fake, main=WRONG, after_runs=2)
    e = rec["functions"]["spin_rate"]
    assert "second_impl.adjudicate" in fake.prompts and not e.get("known_value")
    assert e["known_value_checks"] == [{"check": "known_rate", "first_meets": False, "second_meets": True}]


def test_a_run_with_no_row_while_time_is_left_still_leaves_the_judge_to_decide(tmp_path, monkeypatch):
    fake = Fake(write=[fenced(WRONG_REF)], adjudicate=[verdict("card_ambiguous")])
    root, rec = run_with_clock(tmp_path, monkeypatch, fake, main=RIGHT, after_runs=2, no_row=True)
    e = rec["functions"]["spin_rate"]
    assert "second_impl.adjudicate" in fake.prompts and not e.get("known_value")
    assert e["known_value_checks"] == [{"check": "known_rate", "first_meets": True, "second_meets": False}], \
        "check 1 was compared before the run with no row"


def test_a_check_the_first_version_gives_no_number_for_and_the_second_meets_is_recorded(tmp_path):
    gaps = RIGHT.replace("return 6.283185 / turn_time", "return 6.283185 / turn_time if turn_time < 2.5 else float('nan')")
    proto = protocol()
    proto["oracles"].append({"name": "other_rate", "kind": "published_value", "case": {"turn_time": 3.0}, "measure": "rate",
                             "expected": 18.849555, "tolerance": 0.001})
    fake = Fake(write=[fenced(WRONG_REF)], adjudicate=[verdict("card_ambiguous")])
    root, rec, sent = run_it(tmp_path, fake, main=gaps, proto=proto)
    assert {"check": "other_rate", "first_meets": False, "second_meets": True} in rec["functions"]["spin_rate"][
        "known_value_checks"]


def test_a_second_version_that_gives_no_number_on_a_later_check_with_time_left_leaves_the_judge_to_decide(tmp_path):
    """A first check favours the first version; on the next one the second version gives no number while time is left:
    that is not a cut, and the judge decides as before."""
    gaps = "def spin_rate(turn_time):\n    if turn_time > 2.5:\n        raise ValueError('outside')\n    return 6.283185 * turn_time\n"
    fake = Fake(write=[fenced(gaps)], adjudicate=[verdict("card_ambiguous")])
    root, rec, sent = run_it(tmp_path, fake, main=RIGHT, proto=two_checks())
    e = rec["functions"]["spin_rate"]
    assert "second_impl.adjudicate" in fake.prompts and not e.get("known_value") and not sent
    assert e["known_value_checks"] == [{"check": "known_rate", "first_meets": True, "second_meets": False}]
