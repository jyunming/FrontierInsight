"""A function whose two versions differ is first checked against the plan's known-answer checks, run once with each version
(core/second_impl.py ``SecondImpl._known_value``): the judge is not asked when only the first version meets a known value."""

from __future__ import annotations

import asyncio
import json
import string
import subprocess
import sys
from pathlib import Path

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
