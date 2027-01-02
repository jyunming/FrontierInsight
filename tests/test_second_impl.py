"""core/second_impl.py: key function choice, inputs, comparison (pure), and the whole step with a fake model and a real
interpreter (the comparison really imports both versions in a subprocess)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import string
import subprocess
import sys
import time
from pathlib import Path

import pytest

from core import function_steps as fs
from core import plan_steps
from core import second_impl as si

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = {"write": string.Template((ROOT / "agents" / "second_impl_write.md").read_text(encoding="utf-8")),
           "adjudicate": string.Template((ROOT / "agents" / "second_impl_adjudicate.md").read_text(encoding="utf-8"))}

GOOD_MAIN = '''import numpy as np


# S1
def activation_energy(slope):
    """Activation energy in J/mol from the slope of ln k against 1/T."""
    return -slope * 8.314
'''
MUTANT_MAIN = GOOD_MAIN.replace("-slope * 8.314", "slope * 8.314")  # sign error
UNITS_MAIN = GOOD_MAIN.replace("-slope * 8.314", "-slope * 8.314 / 1000.0")  # J/mol vs kJ/mol
GOOD_REF = "def activation_energy(slope):\n    R = 8.314\n    return -R * slope\n"
BAD_REF = "def activation_energy(slope):\n    R = 8.314\n    return R * slope\n"
SIG = "def activation_energy(slope):"


def protocol(example: bool = True) -> dict:
    step = {"id": "S1", "name": "activation energy", "does": "Ea = -R times the slope of ln k against 1/T",
            "inputs": {"slope": "K, slope of ln k against 1/T"}, "output": "Ea in J/mol", "uses": [],
            "source": "Arrhenius 1889, textbook"}
    if example:
        step["example"] = {"inputs": {"slope": -5000.0}, "expected_formula": "-slope * 8.314"}
    return {"model": {"summary": "kinetics", "equations": [
        {"id": "E1", "formula": "k = A * exp(-Ea / (R * T))", "role": "analyses"}], "steps": [step]}}


def spec_for(proto: dict, name: str = "activation_energy", signature: str = SIG) -> fs.Spec:
    card = plan_steps.parse(proto)[0][0]
    return fs.Spec(name=name, signature=signature, purpose="activation energy", equation="S1", kind=fs.STEP, card=card)


class Fake:
    """A fake model: replies per node, in order; every prompt is kept."""

    def __init__(self, write=(), adjudicate=()):
        self.replies = {"second_impl": list(write), "second_impl.adjudicate": list(adjudicate)}
        self.prompts: list[tuple[str, str]] = []

    async def chat(self, node, messages):
        self.prompts.append((node, messages[0]["content"]))
        queue = self.replies[node]
        if not queue:
            raise AssertionError(f"unexpected request to {node}")
        return queue.pop(0)

    def count(self, node=None):
        return sum(1 for n, _ in self.prompts if node in (None, n))


def fenced(code: str) -> str:
    return "```python\n" + code + "\n```"


def verdict(v: str, reason: str = "r") -> str:
    return json.dumps({"verdict": v, "reason": reason})


def make_quest(tmp_path: Path, main: str = GOOD_MAIN) -> Path:
    root = tmp_path / "quest"
    pkg = root / "code" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text(main, encoding="utf-8")
    return root


def make_run(root: Path):
    async def run(argv):
        def go():
            p = subprocess.run([sys.executable, "-B", *argv], cwd=root, capture_output=True, text=True, timeout=120)
            return p.returncode, p.stdout, p.stderr
        return await asyncio.to_thread(go)
    return run


def build(root: Path, fake: Fake, specs, proto, *, repair_main=None, still_passes=None, **kw) -> si.SecondImpl:
    async def no_repair(name, problem, cases):
        raise AssertionError("repair_main must not be called")

    async def passes(name):
        return True

    return si.SecondImpl(quest_root=root, package="pkg", specs=specs, protocol=proto, prompts=PROMPTS, chat=fake.chat,
                         run=make_run(root), repair_main=repair_main or no_repair, still_passes=still_passes or passes, **kw)


def run_it(tmp_path, fake, *, main=GOOD_MAIN, proto=None, **kw):
    proto = proto or protocol()
    root = make_quest(tmp_path, main)
    s = build(root, fake, [spec_for(proto)], proto, **kw)
    rec = asyncio.run(s.run_all())
    return root, s, rec


# --- pure helpers -----------------------------------------------------------------------------------------------------


def test_build_inputs_scalars_arrays_and_edges():
    cases = si.build_inputs({"x": 2.0, "n": 3, "label": "a", "v": [1.0, 2.0]}, {"x": [0.1, 10]})
    assert 4 <= len(cases) <= si.MAX_INPUTS
    assert cases[0] == {"x": 2.0, "n": 3, "label": "a", "v": [1.0, 2.0]}
    assert {"x": 1.0, "n": 3, "label": "a", "v": [1.0, 2.0]} in cases  # x0.5, an int is not halved
    assert any(c["x"] == 4.0 and c["n"] == 6 for c in cases)
    assert any(c["x"] == 0.1 for c in cases) and any(c["x"] == 10 for c in cases)
    assert any(c["v"] == [2.0, 4.0] for c in cases)
    assert si.build_inputs({"x": 2.0}, {"x": [1, 5]}) == si.build_inputs({"x": 2.0}, {"x": [1, 5]})  # deterministic
    assert len({json.dumps(c, sort_keys=True) for c in cases}) == len(cases)


def test_build_inputs_zero_and_strings_only():
    assert len(si.build_inputs({"x": 0.0})) >= 4
    assert si.build_inputs({"mode": "fast"}) == [{"mode": "fast"}]


def test_same_numbers_arrays_nan_inf_strings():
    assert si.same(1.0, 1.0 + 1e-9) and not si.same(1.0, 1.0 + 1e-5)
    assert si.same(float("nan"), float("nan")) and not si.same(float("nan"), 1.0)
    assert si.same(float("inf"), float("inf")) and not si.same(float("inf"), float("-inf"))
    assert si.same(0.0, 1e-15) and not si.same(0.0, 1e-3)
    assert si.same([1.0, [2.0, 3.0]], [1.0, [2.0, 3.0]]) and not si.same([1.0, 2.0], [1.0, 2.0, 3.0])
    assert si.same(3, 3) and not si.same(3, 4) and si.same("a", "a") and not si.same("a", "b")
    assert not si.same(True, 1) and si.same(True, True)
    assert si.same({"a": 1.0}, {"a": 1.0 + 1e-9}) and not si.same({"a": 1.0}, {"b": 1.0})
    assert si.same(1 + 2j, 1 + 2j) and not si.same(1 + 2j, 1 + 3j)
    assert si.same(si.decode({"f": "nan"}), float("nan")) and si.decode({"f": "inf"}) == math.inf


def test_judge_rows_exceptions_and_excluded():
    inputs = [{"x": 1.0}, {"x": 2.0}, {"x": 3.0}, {"x": 4.0}]
    rows = [{"main": 1.0, "ref": 1.0}, {"main_err": "ValueError: x", "ref_err": "ZeroDivisionError: y"},
            {"main": 3.0, "ref_err": "ValueError: z"}, {"main": [1.0, 2.0], "ref": [1.0, 2.5]}]
    v = si.judge_rows(rows, inputs, si.REL)
    assert v["status"] == "disagree" and v["compared"] == 3 and v["excluded"] == 1
    assert [d["kind"] for d in v["disagreements"]] == ["domain", "value"]
    assert v["disagreements"][0]["inputs"] == {"x": 3.0}
    assert si.judge_rows(rows[:2], inputs[:2], si.REL)["status"] == "agree"
    assert si.judge_rows([rows[1]], inputs[1:2], si.REL)["status"] == "unconfirmed"


def test_a_different_return_shape_with_equal_shared_values_is_not_a_disagreement():
    inputs = [{"x": 1.0}, {"x": 2.0}]
    main = {"Ea": 49.6, "lnA": 15.3, "se_Ea": 0.69, "se_lnA": 0.26}
    ref = {**main, "covariance": [[0.48, 0.18], [0.18, 0.07]]}
    v = si.judge_rows([{"main": main, "ref": ref}, {"main": main, "ref": ref}], inputs, si.REL)
    assert v["status"] == "agree" and not v["disagreements"] and v["compared"] == 2
    assert "only the second version returns covariance" in v["shape_notes"][0]
    assert "those were not compared" in v["shape_notes"][0] and "description" not in v["shape_notes"][0]


def test_a_returned_key_the_second_version_lacks_is_unconfirmed_never_agree():
    main, ref = {"answer": 999, "count": 1}, {"count": 1}
    v = si.judge_rows([{"main": main, "ref": ref}], [{"x": 1.0}], si.REL)
    assert v["status"] == "unconfirmed" and "answer" in v["why"] and not v["disagreements"]
    # the s8 shape: the second version lacks one of the first version's keys
    main = {"Ea": 49.6, "lnA": 15.3, "se_Ea": 0.69, "se_lnA": 0.26}
    ref = {"Ea": 49.6, "lnA": 15.3, "covariance": [[1.0]], "se_Ea": 0.69}
    assert si.judge_rows([{"main": main, "ref": ref}], [{"x": 1.0}], si.REL)["status"] == "unconfirmed"
    assert si.judge_rows([{"main": main, "ref": {**main, "answer": 1}}], [{"x": 1.0}], si.REL)["status"] == "agree"


def test_nothing_shared_is_not_compared_and_never_a_disagreement():
    v = si.judge_rows([{"main": {"a": 1.0}, "ref": {"b": 2.0}}], [{"x": 1.0}], si.REL)
    assert v["status"] == "unconfirmed" and "was not compared" in v["why"] and not v["disagreements"]


def test_a_transformed_first_element_of_a_list_is_still_a_disagreement():
    v = si.judge_rows([{"main": [-4.609, 0.000844], "ref": [0.00996, 0.000844]}], [{"x": 1.0}], si.REL)
    assert v["status"] == "disagree"
    assert si.compare_shared([1.0, 2.0], [1.0, 2.0, 3.0])[1]  # lists of another length still differ


def test_a_step_whose_versions_return_different_shapes_with_equal_values_is_resolved_agree(tmp_path):
    main = GOOD_MAIN.replace("return -slope * 8.314", 'return {"Ea": -slope * 8.314}')
    ref = ("def activation_energy(slope):\n"
           "    return {'Ea': -8.314 * slope, 'covariance': [[1.0]]}\n")
    fake = Fake(write=[fenced(ref)])
    root, s, rec = run_it(tmp_path, fake, main=main)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and rec["calls"] == 1
    assert "only the second version returns covariance" in e["shape_note"] and "limitation" not in e


def test_an_agreement_counts_only_for_the_module_it_was_reached_on_and_a_function_still_there(tmp_path):
    """The agent loop counts a function shown wrong as fixed by FI's record of the second versions: an agreement reached
    on other bytes of the module (a pass cut short before it compared the function again) or about a function since
    removed counts for nothing, nor does a record of an older FI that keeps no fingerprint."""
    ref = "def activation_energy(slope):\n    return -8.314 * slope\n"
    root, _s, rec = run_it(tmp_path, Fake(write=[fenced(ref)]))
    assert rec["functions"]["activation_energy"]["status"] == "agree"
    assert si.agree_now(root) == ["activation_energy"]
    model = root / "code" / "pkg" / "model.py"
    model.write_text(GOOD_MAIN + "\n\ndef helper(x):\n    return x\n", encoding="utf-8")
    assert si.agree_now(root) == [], "the module changed since the agreement"
    model.write_text("def other(slope):\n    return slope\n", encoding="utf-8")
    record = si.load(root)
    record["functions"]["activation_energy"]["code_sha"] = si._sha(model)
    si.save(root, record)
    assert si.agree_now(root) == [], "the function is no longer defined"
    model.write_text(GOOD_MAIN, encoding="utf-8")
    record["functions"]["activation_energy"].pop("code_sha")
    si.save(root, record)
    assert si.agree_now(root) == [], "an older FI's record keeps no fingerprint"


def test_key_functions_order_and_random_skip():
    proto = protocol(example=True)
    proto["model"]["equations"] = [
        {"id": "E1", "formula": "y = a * x", "role": "analyses"}, {"id": "E2", "formula": "z = b * x", "role": "analyses"}]
    proto["model"]["steps"] = [
        {"id": "S1", "name": "slope fit", "does": "fit", "inputs": {"x": "m"}, "output": "o", "uses": [],
         "example": {"inputs": {"x": 2.0}, "expected_formula": "x * 2"}},
        {"id": "S2", "name": "no example", "does": "d", "inputs": {"x": "m"}, "output": "o", "uses": []},
        {"id": "S3", "name": "draw", "does": "noise", "inputs": {"x": "m"}, "output": "o", "uses": [], "random": True}]
    proto["metrics"] = [{"id": "m1", "estimand": "uses z from equation E2"}]
    proto["precision"] = {"metric": "m1"}
    cards = {c["id"]: c for c in plan_steps.parse(proto)[0]}
    specs = [
        fs.Spec("fn_e1", "def fn_e1(x):", "p", "E1"),
        fs.Spec("fn_e2", "def fn_e2(x):", "p", "E2"),
        fs.Spec("fn_s1", "def fn_s1(x):", "p", "S1", kind=fs.STEP, card=cards["S1"]),
        fs.Spec("fn_s2", "def fn_s2(x):", "p", "S2", kind=fs.STEP, card=cards["S2"]),
        fs.Spec("fn_s3", "def fn_s3(x, rng):", "p", "S3", kind=fs.STEP, card=cards["S3"]),
    ]
    chosen, skipped = si.key_functions(specs, proto)
    assert [s.name for s in chosen] == ["fn_s2", "fn_e2", "fn_e1", "fn_s1"]  # no example, feeds the metric, equation, other step
    assert "fn_s3" in skipped and "random" in skipped["fn_s3"]
    assert [s.name for s in si.key_functions(specs, proto, cap=2)[0]] == ["fn_s2", "fn_e2"]


def test_reference_problem():
    spec = spec_for(protocol())
    assert si.reference_problem(GOOD_REF, spec, "pkg") == ""
    assert "does not define" in si.reference_problem("def other(slope):\n    return 1\n", spec, "pkg")
    assert "parameters" in si.reference_problem("def activation_energy(s):\n    return 1\n", spec, "pkg")
    assert "package" in si.reference_problem("from pkg.model import activation_energy\ndef activation_energy(slope):\n    return 1\n", spec, "pkg")
    assert si.reference_problem("", spec, "pkg")


# --- the prompts never carry the main version or an expected number ----------------------------------------------------------


def test_reference_prompt_has_no_main_source_and_no_expected_value(tmp_path):
    fake = Fake(write=[fenced(GOOD_REF)])
    root, s, rec = run_it(tmp_path, fake)
    node, prompt = fake.prompts[0]
    assert node == "second_impl"
    assert "return -slope * 8.314" not in prompt and "8.314 * " not in prompt
    assert "41570" not in prompt  # -(-5000) * 8.314, the expected output FI computed
    assert "expected_formula" not in prompt
    assert "slope = -5000" in prompt  # the example INPUTS are given
    assert "activation_energy(slope)" in prompt
    assert rec["functions"]["activation_energy"]["status"] == "agree"


def test_write_prompt_refuses_a_main_line_in_the_request():
    spec = spec_for(protocol())
    leak = "    return the_secret_main_implementation_line(slope)\n"
    with pytest.raises(ValueError):
        si.write_prompt(spec, template=PROMPTS["write"], protocol=protocol(), specs=[spec],
                        passages="passage\n" + leak, example=None, main_source="def activation_energy(slope):\n" + leak)


def test_a_rewrite_that_shows_the_writer_its_own_line_the_main_version_shares_is_not_refused():
    """Both writers of one description wrote ``n_steps = int(round(total_time / time_step))``; a rewrite shows the second
    writer its own earlier version, so that line is in the request, and it was refused as a leak of the main version. A line
    only the main version has is still refused."""
    spec = spec_for(protocol())
    shared = "    n_steps = int(round(total_time / time_step))\n"
    main = "def activation_energy(slope):\n" + shared + "    return the_secret_main_implementation_line(slope)\n"
    own = "def activation_energy(slope):\n" + shared + "    return other_way(slope)\n"
    note = f"Your earlier version:\n\n```python\n{own}```\n\nA reader of the description judged it wrong.\n"
    prompt = si.write_prompt(spec, template=PROMPTS["write"], protocol=protocol(), specs=[spec], passages="", example=None,
                             rewrite=note, main_source=main, own_source=own)
    assert shared.strip() in prompt
    with pytest.raises(ValueError):  # without its own version, the shared line counts as a leak as before
        si.write_prompt(spec, template=PROMPTS["write"], protocol=protocol(), specs=[spec], passages="", example=None,
                        rewrite=note, main_source=main)
    with pytest.raises(ValueError):  # a line only the main version has is still refused
        si.write_prompt(spec, template=PROMPTS["write"], protocol=protocol(), specs=[spec], passages="", example=None,
                        rewrite=note + "    return the_secret_main_implementation_line(slope)\n", main_source=main,
                        own_source=own)


def test_the_code_lines_of_a_function_are_whole_lines_with_its_decorators_and_without_its_signature():
    source = ("def f(x: float,\n      y: float) -> float:\n    \"\"\"Doc.\"\"\"\n    @cached(size=4)\n    def inner(z):\n"
              "        # a note\n        return z\n\n    a = first(x); b = second(a)\n    return inner(b)\n")
    assert [ln for ln in si._code_lines(source) if ln] == [
        "@cached(size=4)", "def inner(z):", "return z", "a = first(x); b = second(a)", "return inner(b)"]
    assert si._code_lines("def f(x): return first(x)\n") == ["return first(x)"]
    assert si._code_lines('def f(x):\n    """Doc."""\n') == []


def test_a_rewrite_shows_the_writer_its_own_code_on_the_line_of_def():
    spec = spec_for(protocol())
    one = "def activation_energy(slope): return elaborate_calculation_from_the_slope(slope)\n"
    prompt = si.write_prompt(spec, template=PROMPTS["write"], protocol=protocol(), specs=[spec], passages="", example=None,
                             rewrite=one, main_source=one, own_source=one)
    assert "elaborate_calculation_from_the_slope" in prompt


def test_a_signature_over_several_lines_and_a_docstring_are_not_a_leak():
    """The second writer is given the signature. A main version that wrote it over two lines was refused as a leak, and so
    was a docstring line that repeats the description; a line of the code itself is still refused, also on the line of
    ``def``."""
    sig = "def activation_energy(slope: float, reference_temperature: float, pressure: float) -> float"
    spec = si._fs.Spec(name="activation_energy", signature=sig, purpose="The energy from the slope of the Arrhenius plot",
                       equation=spec_for(protocol()).equation)
    main = ("def activation_energy(slope: float,\n                      reference_temperature: float, pressure: float) -> float:\n"
            '    """Energy.\n\n    The energy from the slope of the Arrhenius plot\n    """\n'
            "    return the_secret_main_implementation_line(slope)\n")

    def ask(source, passages=""):
        return si.write_prompt(spec, template=PROMPTS["write"], protocol=protocol(), specs=[spec], passages=passages,
                               example=None, main_source=source)

    assert "reference_temperature: float, pressure: float) -> float" in ask(main)
    assert ask(main.replace("    The energy from the slope of the Arrhenius plot\n", ""))  # the signature alone
    for source in (main, sig + ": return the_secret_main_implementation_line(slope)\n"):
        with pytest.raises(ValueError):
            ask(source, "return the_secret_main_implementation_line(slope)")


def test_reference_lives_in_fi_not_code(tmp_path):
    fake = Fake(write=[fenced(GOOD_REF)])
    root, _s, _rec = run_it(tmp_path, fake)
    assert (root / ".fi" / "second_impl" / "activation_energy.py").is_file()
    assert not list((root / "code").rglob("activation_energy*.py"))


# --- the whole step ---------------------------------------------------------------------------------------------------------


def test_correct_reference_agrees(tmp_path):
    fake = Fake(write=[fenced(GOOD_REF)])
    root, s, rec = run_it(tmp_path, fake)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and e["rounds"] == 0 and e["inputs_tried"] >= 4 and e["disagreements"] == []
    assert rec["calls"] == 1 and fake.count() == 1
    assert si.limitations(rec) == []
    assert json.loads((root / si.RECORD).read_text(encoding="utf-8"))["functions"]["activation_energy"]["status"] == "agree"
    assert rec["code_sha"]


def test_faulty_reference_is_rewritten_once(tmp_path):
    fake = Fake(write=[fenced(BAD_REF), fenced(GOOD_REF)], adjudicate=[verdict("reference_wrong", "the sign is missing")])
    root, s, rec = run_it(tmp_path, fake)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and e["rounds"] == 1 and rec["calls"] == 3
    rewrite_prompt = fake.prompts[2][1]
    assert "the sign is missing" in rewrite_prompt and "return R * slope" in rewrite_prompt  # its own earlier version
    assert "return -slope * 8.314" not in rewrite_prompt  # never the main version


def test_reference_wrong_twice_is_unresolved(tmp_path):
    fake = Fake(write=[fenced(BAD_REF), fenced(BAD_REF)],
                adjudicate=[verdict("reference_wrong"), verdict("reference_wrong")])
    root, s, rec = run_it(tmp_path, fake)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and rec["calls"] == 4  # write, judge, rewrite, judge; no second rewrite
    assert e["rounds"] == 2


def test_faulty_main_is_repaired_and_kept_when_it_still_passes(tmp_path):
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    seen = {}
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()

    async def repair_main(name, problem, cases):
        seen.update(name=name, problem=problem, cases=cases)
        (root / "code" / "pkg" / "model.py").write_text(GOOD_MAIN, encoding="utf-8")
        return True

    async def still_passes(name):
        return True

    s = build(root, fake, [spec_for(proto)], proto, repair_main=repair_main, still_passes=still_passes)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and e["rounds"] == 1 and rec["calls"] == 3
    assert seen["name"] == "activation_energy" and seen["cases"] and "expected" not in seen["problem"].lower()
    assert "neither is known to be right" in seen["problem"] and "the sign of the slope is lost" in seen["problem"]
    assert (root / "code" / "pkg" / "model.py").read_text(encoding="utf-8") == GOOD_MAIN
    assert rec["code_sha"] == si._sha(root / "code" / "pkg" / "model.py")


def test_repair_is_dropped_when_the_function_no_longer_passes_its_tests(tmp_path):
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong")])
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()

    async def repair_main(name, problem, cases):
        (root / "code" / "pkg" / "model.py").write_text(UNITS_MAIN, encoding="utf-8")
        return True

    async def still_passes(name):
        return False

    s = build(root, fake, [spec_for(proto)], proto, repair_main=repair_main, still_passes=still_passes)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved"
    assert (root / "code" / "pkg" / "model.py").read_text(encoding="utf-8") == MUTANT_MAIN  # restored
    assert e["limitation"].startswith("Two independently written versions of step S1")
    assert "gave different results" in e["limitation"] and "slope = " in e["limitation"]
    assert e["limitation"].endswith("the number depends on which is right.")
    assert si.limitations(rec) == [e["limitation"]]


def test_card_ambiguous_is_unresolved_with_the_plain_sentence(tmp_path):
    fake = Fake(write=[fenced(BAD_REF)], adjudicate=[verdict("card_ambiguous", "units are not stated")])
    root, s, rec = run_it(tmp_path, fake)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and rec["calls"] == 2
    assert "Two independently written versions of step S1 (activation energy) gave different results" in e["limitation"]


def test_a_difference_only_where_the_study_never_calls_the_function_is_no_open_point(tmp_path):
    """21 of 34 stored "gave different results" were this: FI doubled an input past where the formula is defined, one
    version returned a number there and the other did not, and the judge found the description silent about it."""
    ref = "def activation_energy(slope):\n    R = 8.314\n    return -R * slope if slope > -8000 else float('nan')\n"
    fake = Fake(write=[fenced(ref)], adjudicate=[verdict("card_ambiguous", "no range is stated")])
    _root, _s, rec = run_it(tmp_path, fake)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and "differ only at inputs FI made up" in e["why"] and si.limitations(rec) == []
    assert e["disagreements"] and rec["calls"] == 2  # what differed is kept, and the judge was asked first


@pytest.mark.parametrize("main", [MUTANT_MAIN, UNITS_MAIN])
def test_a_mutant_of_the_kinetics_function_disagrees(tmp_path, main):
    fake = Fake(write=[fenced(GOOD_REF)])
    root = make_quest(tmp_path, main)
    proto = protocol()
    spec = spec_for(proto)
    s = build(root, fake, [spec], proto)
    (root / ".fi" / "second_impl").mkdir(parents=True)
    (root / ".fi" / "second_impl" / "activation_energy.py").write_text(GOOD_REF, encoding="utf-8")
    entry: dict = {}
    res = asyncio.run(s._compare(spec, entry))
    assert res["status"] == "disagree" and res["compared"] >= 4
    assert res["disagreements"] and res["disagreements"][0]["kind"] == "value"
    # the unmutated main agrees with the same reference
    (root / "code" / "pkg" / "model.py").write_text(GOOD_MAIN, encoding="utf-8")
    assert asyncio.run(s._compare(spec, {}))["status"] == "agree"


def test_arrays_nan_and_exceptions_in_the_real_comparison(tmp_path):
    main = ("import numpy as np\n\ndef f(x, v):\n    if x < 0:\n        raise ValueError('negative')\n"
            "    return np.log(v) * x\n")
    ref = "import numpy as np\n\ndef f(x, v):\n    if x < 0:\n        raise ValueError('neg')\n    return x * np.log(v)\n"
    proto = {"model": {"summary": "s", "equations": [], "steps": []}}
    spec = fs.Spec("f", "def f(x, v):", "p", "E9")
    root = make_quest(tmp_path, main)
    fake = Fake()
    s = build(root, fake, [spec], proto)
    (root / ".fi" / "second_impl").mkdir(parents=True)
    (root / ".fi" / "second_impl" / "f.py").write_text(ref, encoding="utf-8")
    s.max_calls = 0
    # no example and no defaults for x, v: unconfirmed, with the plain reason
    assert asyncio.run(s._compare(spec, {}))["status"] == "unconfirmed"
    spec2 = fs.Spec("f", "def f(x=1.5, v=[1.0, 2.0, 0.0]):", "p", "E9")
    res = asyncio.run(s._compare(spec2, {}))  # log(0) = -inf and a warning: both give -inf; arrays are compared whole
    assert res["status"] == "agree"
    (root / "code" / "pkg" / "model.py").write_text(main.replace("np.log(v) * x", "np.log(v) * x + 1"), encoding="utf-8")
    assert asyncio.run(s._compare(spec2, {}))["status"] == "disagree"


def test_one_version_raising_is_a_domain_disagreement(tmp_path):
    main = "def f(x):\n    return x ** 0.5\n"
    ref = "import math\n\ndef f(x):\n    return math.sqrt(x)\n"
    spec = fs.Spec("f", "def f(x=-1.0):", "p", "E9")
    root = make_quest(tmp_path, main)
    s = build(root, Fake(), [spec], {"model": {"summary": "s", "equations": []}})
    (root / ".fi" / "second_impl").mkdir(parents=True)
    (root / ".fi" / "second_impl" / "f.py").write_text(ref, encoding="utf-8")
    res = asyncio.run(s._compare(spec, {}))
    # x ** 0.5 of a negative float is complex in Python 3, math.sqrt raises
    assert res["status"] == "disagree" and res["disagreements"][0]["kind"] == "domain"


def test_unreadable_reply_is_unconfirmed_not_a_stop(tmp_path):
    fake = Fake(write=["I cannot do that."])
    root, s, rec = run_it(tmp_path, fake)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and "could not be written" in e["limitation"] and rec["calls"] == 1


def test_no_example_inputs_is_unconfirmed(tmp_path):
    proto = protocol(example=False)
    fake = Fake(write=[fenced(GOOD_REF)])
    root, s, rec = run_it(tmp_path, fake, proto=proto)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and "example inputs" in e["limitation"]


# --- resume, cap, identity ---------------------------------------------------------------------------------------------------


def test_a_finished_function_is_not_asked_again(tmp_path):
    fake = Fake(write=[fenced(GOOD_REF)])
    root, s, rec = run_it(tmp_path, fake)
    proto = protocol()
    again = build(root, Fake(), [spec_for(proto)], proto)  # any request would raise
    rec2 = asyncio.run(again.run_all())
    assert rec2["functions"]["activation_energy"]["status"] == "agree" and rec2["calls"] == 1


def test_resume_mid_adjudication_keeps_counts_and_does_not_ask_the_judge_again(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path, MUTANT_MAIN)
    (root / ".fi" / "second_impl").mkdir(parents=True)
    (root / ".fi" / "second_impl" / "activation_energy.py").write_text(GOOD_REF, encoding="utf-8")
    disagreement = {"inputs": {"slope": -5000.0}, "main": "-41570", "other": "41570", "kind": "value"}
    si.save(root, {"code_sha": si._sha(root / "code" / "pkg" / "model.py"), "calls": 2, "functions": {"activation_energy": {
        "status": "working", "rounds": 1, "inputs_tried": 5, "disagreements": [disagreement], "same_family": None,
        "adjudication": {"round": 1, "verdict": "main_wrong", "reason": "sign", "acted": False}}}})

    async def repair_main(name, problem, cases):
        (root / "code" / "pkg" / "model.py").write_text(GOOD_MAIN, encoding="utf-8")
        return True

    async def passes(name):
        return True

    fake = Fake()  # the judge and the writer must not be asked
    s = build(root, fake, [spec_for(proto)], proto, repair_main=repair_main, still_passes=passes)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and fake.count() == 0
    assert e["rounds"] == 1 and rec["calls"] == 3  # the two counted before the crash, plus the repair


def test_a_request_sent_but_not_saved_is_not_sent_again(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path)
    si.save(root, {"calls": 2, "code_sha": si._sha(root / "code" / "pkg" / "model.py"), "functions": {"activation_energy": {
        "status": "working", "rounds": 1, "inputs_tried": 5, "disagreements": [], "pending": {"kind": "adjudicate", "round": 1}}}})
    (root / ".fi" / "second_impl").mkdir(parents=True, exist_ok=True)
    (root / ".fi" / "second_impl" / "activation_energy.py").write_text(GOOD_REF, encoding="utf-8")
    fake = Fake()
    rec = asyncio.run(build(root, fake, [spec_for(proto)], proto).run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and fake.count() == 0 and rec["calls"] == 2


def test_calls_are_counted_before_the_request_and_capped(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path)
    seen = []

    class Peek(Fake):
        async def chat(self, node, messages):
            seen.append(si.load(root)["calls"])  # already written when the request goes out
            return await super().chat(node, messages)

    fake = Peek(write=[fenced(GOOD_REF)])
    asyncio.run(build(root, fake, [spec_for(proto)], proto).run_all())
    assert seen == [1]
    # at the limit nothing is asked
    root2 = make_quest(tmp_path / "two")
    s = build(root2, Fake(), [spec_for(proto)], proto)
    s.max_calls = 0
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and "limit" in e["why"] and rec["calls"] == 0
    assert si.max_calls_for(6) == 24 and si.max_calls_for(4) == 18


def test_cap_limits_how_many_functions_are_written(tmp_path):
    proto = {"model": {"summary": "s", "equations": [], "steps": [
        {"id": f"S{i}", "name": f"step {i}", "does": "d", "inputs": {"x": "m"}, "output": "o", "uses": [],
         "example": {"inputs": {"x": 2.0}, "expected_formula": "x * 2"}} for i in (1, 2, 3)]}}
    cards = plan_steps.parse(proto)[0]
    specs = [fs.Spec(f"f{i}", f"def f{i}(x):", "p", f"S{i}", kind=fs.STEP, card=cards[i - 1]) for i in (1, 2, 3)]
    root = make_quest(tmp_path)
    (root / "code" / "pkg" / "model.py").write_text("".join(f"def f{i}(x):\n    return x * 2\n\n" for i in (1, 2, 3)), encoding="utf-8")
    fake = Fake(write=[fenced(f"def f{i}(x):\n    return 2 * x\n") for i in (1, 2)])
    s = si.SecondImpl(quest_root=root, package="pkg", specs=specs, protocol=proto, prompts=PROMPTS, chat=fake.chat,
                      run=make_run(root), repair_main=lambda *a: None, still_passes=lambda n: None, cap=2)
    rec = asyncio.run(s.run_all())
    assert sorted(rec["functions"]) == ["f1", "f2"] and fake.count() == 2
    assert all(e["status"] == "agree" for e in rec["functions"].values())
    assert s.max_calls == 12


def test_same_family_is_recorded(tmp_path):
    fake = Fake(write=[fenced(GOOD_REF)])
    _root, _s, rec = run_it(tmp_path, fake, family_of=lambda node: "gpt")
    assert rec["functions"]["activation_energy"]["same_family"] is True
    fake = Fake(write=[fenced(GOOD_REF)])
    _root, _s, rec = run_it(tmp_path / "b", fake, family_of=lambda node: "claude" if node == "second_impl" else "gpt")
    assert rec["functions"]["activation_energy"]["same_family"] is False
    fake = Fake(write=[fenced(GOOD_REF)])
    _root, _s, rec = run_it(tmp_path / "c", fake)
    assert rec["functions"]["activation_energy"]["same_family"] is None


def test_random_functions_are_skipped_and_said(tmp_path):
    proto = {"model": {"summary": "s", "equations": [], "steps": []}}
    spec = fs.Spec("draw", "def draw(x, rng):", "p", "E9")
    root = make_quest(tmp_path)
    rec = asyncio.run(build(root, Fake(), [spec], proto).run_all())
    e = rec["functions"]["draw"]
    assert e["status"] == "skipped" and "random" in e["why"] and rec["calls"] == 0


# --- equation functions (the description of an equation used to raise TypeError, so none was ever checked) -------------------


def equation_protocol() -> dict:
    return {"model": {"summary": "x", "equations": [
        {"id": "E1", "formula": "Ea = -R * slope", "role": "analyses", "source": "Arrhenius 1889", "units": {"slope": "K"}}]}}


def test_spec_block_describes_an_equation_function():
    spec = fs.Spec(name="activation_energy", signature=SIG, purpose="activation energy", equation="E1")
    text = si._spec_block(spec, equation_protocol())
    assert "E1: Ea = -R * slope" in text and "source: Arrhenius 1889" in text and "purpose: activation energy" in text


def test_an_equation_function_is_checked_not_left_unconfirmed(tmp_path):
    proto = equation_protocol()
    proto["model"]["equations"][0]["example"] = {"inputs": {"slope": -5000.0}, "expected_formula": "-slope * 8.314"}
    root = make_quest(tmp_path)
    spec = fs.Spec(name="activation_energy", signature=SIG, purpose="activation energy", equation="E1")
    fake = Fake(write=[fenced(GOOD_REF)])
    rec = asyncio.run(build(root, fake, [spec], proto).run_all())
    assert rec["functions"]["activation_energy"]["status"] == "agree" and fake.count("second_impl") == 1


# --- second pass of the external review -------------------------------------------------------------------------------------


def test_no_second_version_is_asked_for_a_function_with_no_usable_example_inputs(tmp_path):
    fake = Fake()  # any request would raise
    root, s, rec = run_it(tmp_path, fake, proto=protocol(example=False))
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and "example inputs" in e["limitation"]
    assert rec["calls"] == 0 and fake.count() == 0


def _repair_setup(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path, MUTANT_MAIN)
    model = root / "code" / "pkg" / "model.py"
    return proto, root, model


def test_a_repair_that_breaks_another_check_of_the_package_is_undone(tmp_path):
    proto, root, model = _repair_setup(tmp_path)

    async def repair(name, problem, cases):
        model.write_text(GOOD_MAIN, encoding="utf-8")
        return True

    async def broke():
        return "E1"

    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong")])
    s = build(root, fake, [spec_for(proto)], proto, repair_main=repair, verify_package=broke)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and "broke another check" in e["why"]
    assert model.read_text(encoding="utf-8") == MUTANT_MAIN, "the repair is not kept"
    assert not (root / si.DIR / "activation_energy.orig.py").exists()


def test_the_package_before_a_repair_is_saved_before_the_repair_writes(tmp_path):
    proto, root, model = _repair_setup(tmp_path)
    seen = {}

    async def repair(name, problem, cases):
        saved = root / si.DIR / "activation_energy.orig.py"
        seen["orig"] = saved.read_text(encoding="utf-8") if saved.is_file() else None
        model.write_text(GOOD_MAIN, encoding="utf-8")
        return True

    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong")])
    rec = asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_main=repair).run_all())
    assert seen["orig"] == MUTANT_MAIN
    assert rec["functions"]["activation_energy"]["status"] == "agree"
    assert not (root / si.DIR / "activation_energy.orig.py").exists(), "kept repair: the saved copy is dropped"


def test_a_run_that_ended_in_the_middle_of_a_repair_gets_the_unverified_code_taken_out(tmp_path):
    proto, root, model = _repair_setup(tmp_path)
    ref = root / si.DIR / "activation_energy.py"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(GOOD_REF, encoding="utf-8")
    (root / si.DIR / "activation_energy.orig.py").write_text(MUTANT_MAIN, encoding="utf-8")
    model.write_text(GOOD_MAIN.replace("8.314", "99.0"), encoding="utf-8")  # written by the repair that was never judged
    si.save(root, {"calls": 3, "functions": {"activation_energy": {
        "status": "working", "rounds": 1, "inputs_tried": 5, "disagreements": [], "same_family": None,
        "repair_pending": True, "pending": {"kind": "repair_main", "round": 1}}}})
    rec = asyncio.run(build(root, Fake(), [spec_for(proto)], proto).run_all())
    assert model.read_text(encoding="utf-8") == MUTANT_MAIN, "the pre-repair file is back"
    assert "repair_pending" not in rec["functions"]["activation_energy"]


DEP_MAIN = "def a(x=2.0):\n    return x + 1.0\n\n\ndef b(x=2.0):\n    return a(x) * 3.0\n"  # a is wrong: it should double
DEP_REF_A = "def a(x=2.0):\n    return 2.0 * x\n"
DEP_REF_B = "def b(x=2.0):\n    return a(x) * 3.0\n"


def _dep_specs():
    return [fs.Spec(name="a", signature="def a(x=2.0):", purpose="double", equation="E1"),
            fs.Spec(name="b", signature="def b(x=2.0):", purpose="triple the double", equation="E2", depends_on=["a"])]


def _dep_protocol():
    return {"model": {"summary": "x", "equations": [{"id": "E1", "formula": "a = 2 * x", "role": "analyses"},
                                                    {"id": "E2", "formula": "b = 3 * a", "role": "analyses"}]}}


def test_a_dependency_with_a_second_version_of_its_own_is_called_through_it(tmp_path):
    root = make_quest(tmp_path, DEP_MAIN)
    proto = _dep_protocol()
    ref_dir = root / si.DIR
    ref_dir.mkdir(parents=True)
    (ref_dir / "a.py").write_text(DEP_REF_A, encoding="utf-8")
    fake = Fake(write=[fenced(DEP_REF_B)], adjudicate=[verdict("card_ambiguous")])
    si.save(root, {"calls": 0, "functions": {"a": {"status": "agree", "rounds": 0, "inputs_tried": 5, "disagreements": [],
                                                   "same_family": None}}})
    rec = asyncio.run(build(root, fake, _dep_specs()[1:], proto).run_all() if False else
                      build(root, fake, _dep_specs(), proto, cap=2).run_all())
    e = rec["functions"]["b"]
    assert e["status"] == "unresolved", "a fault in the dependency is not shared when it has a version of its own"
    assert "deps_from_first_version" not in e


def test_a_dependency_without_one_is_called_from_the_first_version_and_the_record_says_so(tmp_path):
    root = make_quest(tmp_path, DEP_MAIN)
    proto = _dep_protocol()
    fake = Fake(write=[fenced(DEP_REF_B)])
    specs = _dep_specs()[1:]
    rec = asyncio.run(build(root, fake, specs, proto).run_all())
    e = rec["functions"]["b"]
    assert e["status"] == "agree" and e["deps_from_first_version"] == ["a"]


def test_a_stale_entry_checked_again_starts_its_rounds_over(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path, MUTANT_MAIN)
    ref = root / si.DIR / "activation_energy.py"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(GOOD_REF, encoding="utf-8")
    si.save(root, {"calls": 2, "code_sha": "old", "functions": {"activation_energy": {
        "status": "unresolved", "rounds": 2, "inputs_tried": 5, "disagreements": [], "same_family": None}}})
    fake = Fake(adjudicate=[verdict("card_ambiguous")])
    rec = asyncio.run(build(root, fake, [spec_for(proto)], proto).run_all())
    e = rec["functions"]["activation_energy"]
    assert fake.count("second_impl.adjudicate") == 1, "the rounds allowed start again for the changed code"
    assert e["rounds"] == 1 and e["status"] == "unresolved"


def _write_request(tmp_path, record):
    proto = protocol()
    root = make_quest(tmp_path)
    if record is not None:
        (root / ".fi" / "second_impl").mkdir(parents=True)
        (root / si.CAPTURED).write_text(json.dumps(record), encoding="utf-8")
    s = build(root, Fake(), [spec_for(proto)], proto)
    return si.write_prompt(spec_for(proto), template=PROMPTS["write"], protocol=proto, specs=s.specs, passages="",
                           example=None, return_keys=s._return_keys(spec_for(proto)))


def test_the_second_writer_is_told_every_key_the_first_version_returned(tmp_path):
    text = _write_request(tmp_path, {"cases": {}, "returned": {"activation_energy": ["Ea", "ci_Ea", "cov"]}})
    assert "the first version's dict results carried these keys: Ea, ci_Ea, cov. A key may appear only for some inputs" in text


def test_the_second_writer_gets_no_key_list_without_a_record(tmp_path):
    assert "What it must return" not in _write_request(tmp_path, None)


def test_a_key_the_first_version_has_at_any_depth_that_the_second_lacks_is_unconfirmed_with_its_path():
    one = [{"x": 1.0}]
    nested = si.judge_rows([{"main": {"result": {"a": 1, "b": 2}}, "ref": {"result": {"a": 1}}}], one, si.REL)
    assert nested["status"] == "unconfirmed" and "result.b" in nested["why"]
    in_list = si.judge_rows([{"main": {"rows": [{"a": 1, "b": 2}]}, "ref": {"rows": [{"a": 1}]}}], one, si.REL)
    assert in_list["status"] == "unconfirmed" and "rows[0].b" in in_list["why"]
    # the second version may carry more at depth; a real difference at depth is still a disagreement
    assert si.judge_rows([{"main": {"result": {"a": 1}}, "ref": {"result": {"a": 1, "c": 3}}}], one, si.REL)["status"] == "agree"
    assert si.judge_rows([{"main": {"result": {"a": 1.0}}, "ref": {"result": {"a": 1.5}}}], one, si.REL)["status"] == "disagree"


def test_the_comparison_calls_the_function_after_the_study_file_has_set_the_package_constants(tmp_path):
    """The package's constant is set by simulate.py when the study runs; the comparison loads simulate.py the same way
    before calling, so the first version returns a value instead of raising NameError."""
    pkg = tmp_path / "code" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text("def scaled(x):\n    return x * LIMIT\n", encoding="utf-8")
    (tmp_path / "code" / "simulate.py").write_text("from pkg import model\nmodel.LIMIT = 4\n", encoding="utf-8")
    (tmp_path / "ref.py").write_text("def scaled(x):\n    return x * 4\n", encoding="utf-8")
    (tmp_path / "inputs.json").write_text(json.dumps([{"x": 1.0}, {"x": 2.0}]), encoding="utf-8")

    def rows(study: str) -> dict:
        script = si.compare_script(code_dir="code", module="pkg.model", name="scaled", reference="ref.py",
                                   inputs="inputs.json", uses=[], study=study)
        p = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=120)
        return si.parse_output(p.stdout)

    without = rows("")
    assert "NameError" in without["rows"][0]["main_err"]  # what the comparison did before: it raised, the other did not
    got = rows("code/simulate.py")
    assert si.judge_rows(got["rows"], [{"x": 1.0}, {"x": 2.0}], si.REL)["status"] == si.AGREE
    assert [r["main"] for r in got["rows"]] == [4.0, 8.0]


def test_both_versions_raising_alike_is_a_comparison_that_could_not_run():
    rows = [{"main_err": "NameError: LIMIT", "ref_err": "NameError: LIMIT"}]
    res = si.judge_rows(rows, [{"x": 1.0}], si.REL)
    assert res["status"] == si.UNCONFIRMED and not res["disagreements"]


def test_the_study_file_is_loaded_with_the_environment_the_trial_harness_gives_it(tmp_path):
    """A study file that reads FI's thresholds when it loads gets them in the comparison too, as in a trial."""
    pkg = tmp_path / "code" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text("def scaled(x):\n    return x * LIMIT\n", encoding="utf-8")
    (tmp_path / "code" / "simulate.py").write_text(
        "import json, os\nfrom pkg import model\nTHRESHOLDS = json.loads(os.environ['FI_THRESHOLDS'])\n"
        "KIND = os.environ['FI_CELL_KIND']\nmodel.LIMIT = 4\n", encoding="utf-8")
    (tmp_path / "ref.py").write_text("def scaled(x):\n    return x * 4\n", encoding="utf-8")
    (tmp_path / "inputs.json").write_text(json.dumps([{"x": 1.0}]), encoding="utf-8")
    script = si.compare_script(code_dir="code", module="pkg.model", name="scaled", reference="ref.py",
                               inputs="inputs.json", uses=[], study="code/simulate.py")
    for inherited in ({}, {"FI_THRESHOLDS": '{"x": 1}', "FI_CELL_KIND": "search"}):
        env = {k: v for k, v in os.environ.items() if k not in ("FI_THRESHOLDS", "FI_CELL_KIND")}
        p = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path, capture_output=True, text=True,
                           timeout=120, env={**env, **inherited})
        got = si.parse_output(p.stdout)
        assert "study_load_error" not in got, got
        assert [r["main"] for r in got["rows"]] == [4.0]


def test_the_study_file_never_sees_a_threshold_or_kind_inherited_from_the_process_that_started_the_comparison(tmp_path):
    pkg = tmp_path / "code" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text("def seen(x):\n    return [THRESHOLDS, KIND]\n", encoding="utf-8")
    (tmp_path / "code" / "simulate.py").write_text(
        "import json, os\nfrom pkg import model\nmodel.THRESHOLDS = json.loads(os.environ['FI_THRESHOLDS'])\n"
        "model.KIND = os.environ['FI_CELL_KIND']\n", encoding="utf-8")
    (tmp_path / "ref.py").write_text("def seen(x):\n    return [{}, 'check']\n", encoding="utf-8")
    (tmp_path / "inputs.json").write_text(json.dumps([{"x": 1.0}]), encoding="utf-8")
    script = si.compare_script(code_dir="code", module="pkg.model", name="seen", reference="ref.py",
                               inputs="inputs.json", uses=[], study="code/simulate.py")
    env = {**os.environ, "FI_THRESHOLDS": '{"x": 1}', "FI_CELL_KIND": "search"}
    p = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=env)
    got = si.parse_output(p.stdout)
    assert si.judge_rows(got["rows"], [{"x": 1.0}], si.REL)["status"] == si.AGREE, got


# --- a version that could not run is not a disagreement; the study is set up as a trial sets it up -------------------------


def test_a_version_that_raised_on_every_input_was_not_compared():
    inputs = [{"x": 1.0}, {"x": 2.0}, {"x": 3.0}]
    first = [{"main_err": "NameError: name 'LIMIT' is not defined", "ref": 4.0} for _ in inputs]
    res = si.judge_rows(first, inputs, si.REL)
    assert res["status"] == si.UNCONFIRMED and not res["disagreements"] and res["compared"] == 0
    assert res["why"] == "the first version could not be run in the comparison: NameError (the study's setup trial was not run)"
    assert "did not run to the end" in si.judge_rows(first, inputs, si.REL, setup="failed")["why"]
    assert "ran to the end" in si.judge_rows(first, inputs, si.REL, setup="ran")["why"]
    second = [{"main": 4.0, "ref_err": "ModuleNotFoundError: no module named q"} for _ in inputs]
    assert si.judge_rows(second, inputs, si.REL)["why"].startswith("the second version could not be run in the comparison: Mod")
    # an error that can be the version's own fault, on every input, is a disagreement the judge can settle
    for fault in ("AttributeError: 'float' object has no attribute 'sum'", "UnboundLocalError: local variable 'a'"):
        own = [{"main_err": fault, "ref": 4.0} for _ in inputs]
        assert si.judge_rows(own, inputs, si.REL)["status"] == si.DISAGREE
    # every error must be a missing name: a missing name on one input and another error on the rest is a disagreement
    mixed = [{"main_err": "NameError: x", "ref": 4.0}, {"main_err": "ZeroDivisionError: y", "ref": 4.0},
             {"main_err": "ZeroDivisionError: y", "ref": 4.0}]
    assert si.judge_rows(mixed, inputs, si.REL)["status"] == si.DISAGREE
    # a domain error on every input is a result of the function, not a version that could not run
    domain = [{"main": 4.0, "ref_err": "ValueError: math domain error"} for _ in inputs]
    assert si.judge_rows(domain, inputs, si.REL)["status"] == si.DISAGREE
    # raising on only some inputs is still a disagreement about where the versions differ (a known positive)
    some = [{"main_err": "NameError: x", "ref": 4.0}, {"main": 4.0, "ref": 4.0}, {"main": 4.0, "ref": 4.0}]
    assert si.judge_rows(some, inputs, si.REL)["status"] == si.DISAGREE


def _study_quest(tmp_path: Path, main: str, simulate: str) -> Path:
    pkg = tmp_path / "code" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text(main, encoding="utf-8")
    (tmp_path / "code" / "simulate.py").write_text(simulate, encoding="utf-8")
    (tmp_path / "ref.py").write_text("def scaled(x):\n    return x * 4\n", encoding="utf-8")
    (tmp_path / "inputs.json").write_text(json.dumps([{"x": 1.0}, {"x": 2.0}]), encoding="utf-8")
    return tmp_path


CONFIGURED_BY_THE_ENTRY = (
    "from pkg import model\n\n\ndef _configure(limit):\n    model.LIMIT = limit\n\n\n"
    "def run_trial(cell, trial_id, seed):\n    _configure(cell['limit'])\n    return {'y': 1.0}\n")


def _compare_rows(root: Path, setup) -> dict:
    script = si.compare_script(code_dir="code", module="pkg.model", name="scaled", reference="ref.py",
                               inputs="inputs.json", uses=[], study="code/simulate.py", setup=setup)
    p = subprocess.run([sys.executable, "-B", "-c", script], cwd=root, capture_output=True, text=True, timeout=120)
    return si.parse_output(p.stdout)


def test_a_constant_the_entry_sets_is_set_before_the_versions_are_called(tmp_path):
    """The study's entry sets the package's constant when a trial runs (not when the file loads). Calling the entry once on
    a setting that ran puts the comparison in the same state; without it the first version raises NameError."""
    root = _study_quest(tmp_path, "def scaled(x):\n    return x * LIMIT\n", CONFIGURED_BY_THE_ENTRY)
    inputs = [{"x": 1.0}, {"x": 2.0}]
    bare = _compare_rows(root, None)
    assert "NameError" in bare["rows"][0]["main_err"]
    assert si.judge_rows(bare["rows"], inputs, si.REL)["status"] == si.UNCONFIRMED
    got = _compare_rows(root, {"entry": "run_trial", "cell": {"limit": 4}, "kind": "scan"})
    assert [r["main"] for r in got["rows"]] == [4.0, 8.0]
    assert si.judge_rows(got["rows"], inputs, si.REL)["status"] == si.AGREE
    # a known positive: with the constant set, a first version that really differs is still a disagreement
    (root / "code" / "pkg" / "model.py").write_text("def scaled(x):\n    return x * LIMIT * 2\n", encoding="utf-8")
    off = _compare_rows(root, {"entry": "run_trial", "cell": {"limit": 4}, "kind": "scan"})
    res = si.judge_rows(off["rows"], inputs, si.REL)
    assert res["status"] == si.DISAGREE and res["disagreements"][0]["kind"] == "value"


def test_a_setup_trial_that_fails_leaves_the_comparison_to_say_which_version_could_not_run(tmp_path):
    root = _study_quest(tmp_path, "def scaled(x):\n    return x * LIMIT\n",
                        "def run_trial(cell, trial_id, seed):\n    raise RuntimeError('no')\n")
    got = _compare_rows(root, {"entry": "run_trial", "cell": {}, "kind": "scan"})
    assert "study_load_error" not in got
    assert si.judge_rows(got["rows"], [{"x": 1.0}, {"x": 2.0}], si.REL)["why"].startswith("the first version could not be run")


def test_the_run_fi_made_gives_the_setting_the_comparison_sets_the_study_up_with(tmp_path):
    root = _study_quest(tmp_path, "def scaled(x):\n    return x * LIMIT\n",
                        "from pkg import model\n\n\ndef run_cell(cell):\n    model.LIMIT = cell['limit']\n    "
                        "return {'y': model.scaled(1.0)}\n")
    asyncio.run(si.capture_inputs(make_run(root), root, "pkg", ["scaled"], [{"limit": 4}, {"limit": 5}], deterministic=True,
                                  in_each_run={"t": [1, 2]}))
    setup = si.read_captured(root)["setup"]
    assert setup["entry"] == "run_cell" and setup["kind"] == "scan" and setup["cell"]["t"] == [1, 2]
    assert setup["cell"]["limit"] in (4, 5) and setup["thresholds"] == {} and setup["duration_s"] > 0


def test_a_comparison_where_the_first_version_cannot_run_is_not_sent_to_the_judge(tmp_path):
    """The recorded fault: the first version raised on every input, the judge was asked, and the paper said the two
    versions disagree. Now the step is unconfirmed, nothing is asked and no sentence says they disagree."""
    main = GOOD_MAIN.replace("-slope * 8.314", "-slope * MISSING_CONSTANT")
    fake = Fake(write=[fenced(GOOD_REF)])
    root, s, rec = run_it(tmp_path, fake, main=main)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and not e["disagreements"]
    assert fake.count("second_impl.adjudicate") == 0
    assert "the first version could not be run in the comparison: NameError" in e["limitation"]
    assert "setup trial was not run" in e["limitation"]  # no study file here: nothing was set up
    assert "different results" not in e["limitation"]


def test_the_judge_is_shown_the_values_the_plan_fixes():
    proto = protocol()
    proto["constants"] = {"gas_constant": 8.314, "true_energy": 60}
    proto["numerical_settings"] = {"tol": 1e-10}
    block = si._spec_block(spec_for(proto), proto)
    assert "gas_constant = 8.314" in block and "true_energy = 60" in block and "tol = " in block
    assert "not results" in block
    assert "the plan fixes" not in si._spec_block(spec_for(protocol()), protocol())


def test_fixed_values_are_never_cut_inside_an_entry_and_never_hold_a_result_field():
    proto = protocol()
    proto["constants"] = {f"c{i}": 0.123456789012 + i for i in range(80)}
    proto["metrics"] = [{"id": "m", "known_value": 987654.321, "reference": "R-REF"}]
    proto["oracles"] = [{"name": "o", "expected": 424242.5}]
    proto["acceptance"] = {"rule": "ACCEPT-RULE"}
    text = si._fixed_values(proto)
    assert "more not shown" in text and len(text) < si.FIXED_VALUES_CHARS + 300
    shown = [e for e in text.split(": ", 1)[1].split("; ")]
    assert all(e.rsplit(" = ", 1)[-1].replace(" (", " ").split(" ")[0].count(".") <= 1 for e in shown)  # a number, whole
    assert shown[0].startswith("constant c0 = 0.123456789012")
    for held_result in ("987654", "R-REF", "424242", "ACCEPT-RULE"):
        assert held_result not in text


def test_the_sentence_gives_each_versions_result_and_labels_the_inputs():
    cases = [{"inputs": {"slope": -5000.0}, "kind": "value", "main": "41570", "other": "20785"}]
    sentence = si.limitation_unresolved(spec_for(protocol()), cases)
    inputs_at, results_at = sentence.index("slope = -5000"), sentence.index("41570")
    assert "inputs" in sentence[:inputs_at] and inputs_at < results_at < sentence.index("20785")
    assert "41570" not in sentence[:inputs_at] and "slope" not in sentence[results_at:]
    assert "41570" in si.cases_text(cases) and "20785" in si.cases_text(cases)


def test_the_setup_is_the_fastest_setting_that_ran_with_its_thresholds_and_seed(tmp_path):
    root = _study_quest(tmp_path, "def scaled(x):\n    return x * LIMIT\n",
                        "import os, time, json\nfrom pkg import model\n\n\ndef run_cell(cell):\n"
                        "    model.LIMIT = cell['limit']\n    time.sleep(cell['wait'])\n    return {'y': 1.0}\n")
    cells = [{"limit": 4, "wait": 1.5}, {"limit": 5, "wait": 0.0}, {"limit": 6, "wait": 0.7}]
    asyncio.run(si.capture_inputs(make_run(root), root, "pkg", ["scaled"], cells, deterministic=True,
                                  thresholds={"cut": 3}))
    rec = si.read_captured(root)
    setup = rec["setup"]
    assert setup["cell"]["limit"] == 5 and setup["thresholds"] == {"cut": 3}
    assert setup["duration_s"] == rec["took"]["1"] == min(rec["took"].values())
    assert set(rec["took"]) == {"0", "1", "2"}


def test_a_setup_trial_gets_the_thresholds_of_the_trials_and_the_versions_calls_do_not(tmp_path):
    study = ("import os, json\nfrom pkg import model\n\n\ndef run_trial(cell, trial_id, seed):\n"
             "    model.CUT = json.loads(os.environ['FI_THRESHOLDS'])['cut']\n    model.SEED = seed\n    return {'y': 1.0}\n")
    root = _study_quest(tmp_path, "import os\n\n\ndef scaled(x):\n    return [x * CUT, SEED, os.environ['FI_THRESHOLDS'], "
                                  "os.environ['FI_CELL_KIND']]\n", study)
    got = _compare_rows(root, {"entry": "run_trial", "cell": {}, "kind": "scan", "thresholds": {"cut": 3}, "seed": 17})
    assert got["setup"] == "ran"
    assert got["rows"][0]["main"] == [3.0, 17, "{}", "check"]


def test_a_comparison_with_a_setup_trial_runs_apart_from_the_quest_and_leaves_its_outputs_alone(tmp_path):
    """The comparison now runs a real trial: it must run from a copy (as FI's capture run does), neither reading nor
    leaving the study's kept values, and the study's outputs stay as they were."""
    from core.execution import ExecutionResult
    from core.outside_run import OutsideExecutor

    class Inner:
        async def execute(self, cmd, *, cwd, timeout_s, env=None):
            done = await asyncio.to_thread(subprocess.run, cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s,
                                           env=env)
            return ExecutionResult(done.returncode, done.stdout, done.stderr, 0.0)

    study = ("import os\nfrom pkg import model\n\n\ndef run_trial(cell, trial_id, seed):\n"
             "    os.makedirs('data/results/cache', exist_ok=True)\n"
             "    model.KEPT = os.path.isfile('data/results/cache/kept.txt')\n"
             "    open('data/results/cache/kept.txt', 'w').write('x')\n    open('data/results/x.txt', 'w').write('x')\n"
             "    open('figure.png', 'w').write('x')\n    model.LIMIT = 4\n    return {'y': 1.0}\n")
    proto = protocol(example=False)
    root = make_quest(tmp_path, "def activation_energy(slope):\n    return [slope * LIMIT, KEPT]\n")
    (root / "code" / "simulate.py").write_text(study, encoding="utf-8")
    (root / "data" / "results" / "cache").mkdir(parents=True)
    (root / "data" / "results" / "cache" / "kept.txt").write_text("the study's own", encoding="utf-8")
    record = {"cases": {"activation_energy": [{"slope": 2.0}]}, "ran": [0],
              "setup": {"entry": "run_trial", "cell": {}, "kind": "scan", "thresholds": {}, "seed": 1, "duration_s": 0.1}}
    (root / ".fi" / "second_impl").mkdir(parents=True)
    (root / si.CAPTURED).write_text(json.dumps(record), encoding="utf-8")
    before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file() and ".fi" not in p.parts
              and "__pycache__" not in p.parts}
    executor = OutsideExecutor(Inner(), root, base=tmp_path / "scratch", share=False, only_named=True)
    seen_extra = []

    async def run(argv, extra_s=0.0):
        seen_extra.append(extra_s)
        ran = await executor.execute([sys.executable, "-B", *argv], cwd=root, timeout_s=300)
        return ran.returncode, ran.stdout, ran.stderr

    fake = Fake(write=[fenced("def activation_energy(slope):\n    return [slope * 4, False]\n")])
    s = si.SecondImpl(quest_root=root, package="pkg", specs=[spec_for(proto)], protocol=proto, prompts=PROMPTS,
                      chat=fake.chat, run=run, repair_main=None, still_passes=None,
                      captured=record["cases"])
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree", e  # the cached value the study kept was not read: KEPT is False in the trial
    assert seen_extra and seen_extra[0] == 0.1  # the time FI measured for the setup trial is added to the limit
    after = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file() and ".fi" not in p.parts
             and "__pycache__" not in p.parts}
    assert after == before, set(after) ^ set(before)


def _apart_runner(exec_env, *, comparison, timeout_s=600):
    from types import SimpleNamespace

    from core.engine import Engine

    seen = {}

    async def run_in_env(argv, **kw):
        seen.update(kw)
        return 0, "", ""

    me = SimpleNamespace(_run_in_env=run_in_env, config=SimpleNamespace(execution=SimpleNamespace(timeout_s=timeout_s)))
    return Engine._run_apart_from_study(me, exec_env, comparison=comparison), seen


def test_the_comparison_keeps_an_unset_environment_and_the_captures_runs_keep_an_empty_one():
    run, seen = _apart_runner(None, comparison=True)
    asyncio.run(run(["-c", "x"]))
    assert seen["env"] is None and seen["apart"] is True
    run, seen = _apart_runner(None, comparison=False)
    asyncio.run(run(["x"]))
    assert seen["env"] == {} and seen["apart"] is True
    run, seen = _apart_runner({"A": "1"}, comparison=True)
    asyncio.run(run(["x"]))
    assert seen["env"] == {"A": "1"}


def test_the_comparisons_base_limit_is_never_under_what_it_had_before_and_adds_the_setup_time():
    run, seen = _apart_runner({}, comparison=True, timeout_s=600)  # the capture budget of a 600 s limit is under 180 s
    asyncio.run(run(["x"]))
    assert seen["timeout_s"] == si.COMPARE_BASE_S
    asyncio.run(run(["x"], extra_s=41.2))
    assert seen["timeout_s"] == si.COMPARE_BASE_S + 42
    run, seen = _apart_runner({}, comparison=False, timeout_s=600)
    asyncio.run(run(["x"]))
    assert seen["timeout_s"] < si.COMPARE_BASE_S  # the capture's own limit is unchanged


def test_the_setup_state_is_in_the_record_and_an_agreement_on_an_unset_study_says_so(tmp_path):
    study = "def run_trial(cell, trial_id, seed):\n    raise RuntimeError('no')\n"
    proto = protocol(example=False)
    root = make_quest(tmp_path, "def activation_energy(slope):\n    return -slope * 8.314\n")
    (root / "code" / "simulate.py").write_text(study, encoding="utf-8")
    (root / ".fi" / "second_impl").mkdir(parents=True)
    record = {"cases": {"activation_energy": [{"slope": 2.0}]}, "ran": [0],
              "setup": {"entry": "run_trial", "cell": {}, "kind": "scan", "thresholds": {}, "seed": 1, "duration_s": 0.1}}
    (root / si.CAPTURED).write_text(json.dumps(record), encoding="utf-8")
    fake = Fake(write=[fenced(GOOD_REF)])
    s = build(root, fake, [spec_for(proto)], proto, captured=record["cases"])
    e = asyncio.run(s.run_all())["functions"]["activation_energy"]
    assert e["status"] == "agree" and e["setup"] == "failed"  # the verdict is unchanged
    assert "setup trial did not run to the end" in e["setup_note"] and e["setup_note"] in e["why"]


def test_a_run_that_ran_out_of_time_is_not_run_again(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path, GOOD_MAIN)
    (root / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    (root / ".fi" / "second_impl").mkdir(parents=True)
    record = {"cases": {}, "ran": [0], "setup": {"entry": "run_cell", "cell": {}, "kind": "scan", "thresholds": {},
                                                  "duration_s": 5.0}}
    (root / si.CAPTURED).write_text(json.dumps(record), encoding="utf-8")
    calls = []

    async def run(argv, extra_s=0.0):
        calls.append(extra_s)
        return -1, "", "partial\n" + si.TIMED_OUT

    s = build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto)
    s.run = run
    e = asyncio.run(s.run_all())["functions"]["activation_energy"]
    assert calls == [5.0], calls
    assert e["status"] == "unconfirmed" and "did not finish in time" in e["why"]


def _stopped_after_two(root, seen):
    """A run of the real comparison script whose output is cut as a time limit cuts it: two rows, then part of a third."""
    async def run(argv, extra_s=0.0):
        inputs = json.loads((root / argv[2]).read_text(encoding="utf-8"))
        seen["n"] = len(inputs)
        p = subprocess.run([sys.executable, "-B", "-c", argv[1], *argv[2:]], cwd=root, capture_output=True, text=True,
                           timeout=120)
        rows = [line for line in p.stdout.splitlines() if line.startswith("SECOND_IMPL_ROW: ")]
        assert len(rows) == len(inputs), p.stdout[-400:]
        kept = rows[:2] + [rows[2][:25]]   # stopped while it wrote the third
        return -1, "noise\n" + "\n".join(kept), "partial\n" + si.TIMED_OUT
    return run


def test_a_comparison_stopped_by_its_time_limit_is_judged_on_the_inputs_it_compared(tmp_path):
    """Old code: a comparison that ran out of time compared nothing ("did not finish in time"), however many inputs it
    had already run. Now the inputs it compared are judged: agreement on only some of them is not a confirmation (it
    stays unconfirmed and says how many of how many), and a disagreement on them is a disagreement."""
    proto = protocol()
    root = make_quest(tmp_path, GOOD_MAIN)
    (root / ".fi" / "second_impl").mkdir(parents=True)
    seen = {}
    s = build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto)
    s.run = _stopped_after_two(root, seen)
    e = asyncio.run(s.run_all())["functions"]["activation_energy"]
    assert seen["n"] > 2
    assert e["status"] == "unconfirmed" and e["inputs_tried"] == 2 and e["inputs_planned"] == seen["n"], e
    assert f"agree on the 2 of {seen['n']} inputs" in e["why"], e

    bad = make_quest(tmp_path / "bad", MUTANT_MAIN)
    (bad / ".fi" / "second_impl").mkdir(parents=True)
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    s = build(bad, fake, [spec_for(proto)], proto)
    s.run = _stopped_after_two(bad, {})
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] != "agree" and e["disagreements"] and rec["calls"] >= 2, (e, rec["calls"])


def test_the_rows_of_a_stopped_comparison_end_at_the_first_line_that_is_not_the_next_input():
    row = lambda i, v: "SECOND_IMPL_ROW: " + json.dumps({"i": i, "row": {"main": v}, "setup": "ran"})
    got = si.parse_rows("\n".join([row(0, 1), "printed by the function", row(1, 2)]))
    assert {k: got[k] for k in ("rows", "setup")} == {"rows": [{"main": 1}, {"main": 2}], "setup": "ran"}
    assert si.parse_rows("\n".join([row(0, 1), row(5, 9), row(1, 2)]))["rows"] == [{"main": 1}]  # out of order
    assert si.parse_rows("\n".join([row(0, 1), row(1, 2)[:20]]))["rows"] == [{"main": 1}]  # cut short
    assert si.parse_rows("SECOND_IMPL_ROW: {\"row\": {\"main\": 1}}") is None  # no index: not the harness's
    assert si.parse_rows("nothing\n" + si.TIMED_OUT) is None


def _stopped_once(root, seen):
    """The real comparison script; its first run is cut after two inputs as a time limit cuts it, later runs finish.
    Records each run's extra time and the first input it compared."""
    async def run(argv, extra_s=0.0):
        p = subprocess.run([sys.executable, "-B", "-c", argv[1], *argv[2:]], cwd=root, capture_output=True, text=True,
                           timeout=120)
        rows = [line for line in p.stdout.splitlines() if line.startswith("SECOND_IMPL_ROW: ")]
        seen.setdefault("runs", []).append({"extra_s": extra_s, "first": json.loads(rows[0][17:])["i"] if rows else None,
                                            "n": len(json.loads((root / argv[2]).read_text(encoding="utf-8")))})
        if len(seen["runs"]) == 1:
            return -1, "\n".join(rows[:2]), "partial\n" + si.TIMED_OUT
        return p.returncode, p.stdout, p.stderr
    return run


def test_a_comparison_the_time_limit_stopped_compares_the_inputs_left_once_more(tmp_path):
    """Old code: a comparison stopped at its time limit was judged on the inputs it had finished and stayed unconfirmed,
    however little time the rest needed. Now the inputs left are run once more, with a limit from how long the slowest
    finished input took, and the comparison is judged on all of them."""
    proto = protocol()
    root = make_quest(tmp_path, GOOD_MAIN)
    (root / ".fi" / "second_impl").mkdir(parents=True)
    seen = {}
    s = build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto, more_time_s=600)
    s.run = _stopped_once(root, seen)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    first, second = seen["runs"][0], seen["runs"][1]
    assert first["first"] == 0 and second["first"] == 2, seen  # the second run starts where the first stopped
    assert 1 <= second["extra_s"] < 600, seen
    assert e["status"] == "agree" and e["inputs_tried"] == first["n"] and "inputs_planned" not in e, e
    assert e["inputs_in_a_second_run"] == first["n"] - 2
    # what the second run really took is charged to the study, and kept for a resumed quest
    assert 0 < rec["more_time_spent_s"] and s.more_time_s == pytest.approx(600 - e["more_time_s"], abs=0.2), (rec, s.more_time_s)

    assert si.load(root).get("more_time_spent_s") == rec["more_time_spent_s"]
    resumed = build(root, Fake(), [spec_for(proto)], proto, more_time_s=rec["more_time_spent_s"])
    resumed.record = si.load(root)
    resumed.more_time_s = max(0.0, resumed.more_time_s - float(resumed.record.get("more_time_spent_s") or 0.0))
    assert resumed.more_time_s == 0.0  # a resumed quest does not get the time again


def test_the_inputs_left_are_not_run_again_when_the_study_has_no_time_left_for_it(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path, GOOD_MAIN)
    (root / ".fi" / "second_impl").mkdir(parents=True)
    seen = {}
    s = build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto, more_time_s=0)
    s.run = _stopped_once(root, seen)
    e = asyncio.run(s.run_all())["functions"]["activation_energy"]
    assert len(seen["runs"]) == 1 and e["status"] == "unconfirmed" and e["inputs_tried"] == 2, (seen, e)
    assert e["more_time_needed_s"] >= 0


def test_the_slowest_input_is_read_from_when_each_ended():
    assert si.slowest_row_s([1.0, 1.5, 4.0]) == 2.5
    assert si.slowest_row_s([3.0]) == 3.0
    assert si.slowest_row_s([]) is None and si.slowest_row_s([1.0, float("nan")]) is None
    row = lambda i: "SECOND_IMPL_ROW: " + json.dumps({"i": i, "row": {"main": i}, "setup": "ran", "t": 0.5 * i})
    assert si.parse_rows("\n".join([row(3), row(4)]), start=3) == {
        "rows": [{"main": 3}, {"main": 4}], "setup": "ran", "t": [1.5, 2.0]}
    assert si.parse_rows(row(0), start=3) is None


def test_a_comparison_stopped_before_any_input_records_none_compared(tmp_path):
    proto = protocol()
    root = make_quest(tmp_path, GOOD_MAIN)
    (root / ".fi" / "second_impl").mkdir(parents=True)

    async def run(argv, extra_s=0.0):
        return -1, "", "loading\n" + si.TIMED_OUT

    s = build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto)
    s.run = run
    e = asyncio.run(s.run_all())["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and e["inputs_tried"] == 0 and e["inputs_planned"] > 0, e


def test_what_the_compared_functions_print_does_not_become_a_row(tmp_path):
    root = make_quest(tmp_path, GOOD_MAIN.replace("def activation_energy(slope):",
                                                  "def activation_energy(slope):\n    print('SECOND_IMPL_ROW: {}')"))
    (root / ".fi" / "second_impl").mkdir(parents=True)
    (root / ".fi" / "second_impl" / "activation_energy.py").write_text(GOOD_REF, encoding="utf-8")
    (root / ".fi" / "second_impl" / "in.json").write_text(json.dumps([{"slope": -1.0}, {"slope": -2.0}]), encoding="utf-8")
    script = si.compare_script(code_dir="code", module="pkg.model", name="activation_energy",
                               reference=".fi/second_impl/activation_energy.py", inputs=".fi/second_impl/in.json", uses=[])
    p = subprocess.run([sys.executable, "-B", "-c", script], cwd=root, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHONPATH": str(root / "code")})
    assert len(si.parse_rows(p.stdout)["rows"]) == 2, p.stdout
    assert len(si.parse_output(p.stdout)["rows"]) == 2


# --- what is compared is what both versions return ----------------------------------------------------------------------


def _script_rows(tmp_path, main_src: str, ref_src: str, inputs: list) -> list:
    pkg = tmp_path / "code" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "model.py").write_text(main_src, encoding="utf-8")
    (tmp_path / "ref.py").write_text(ref_src, encoding="utf-8")
    (tmp_path / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
    script = si.compare_script(code_dir="code", module="pkg.model", name="level", reference="ref.py", inputs="inputs.json",
                               uses=[])
    p = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    return si.parse_output(p.stdout)["rows"]


MAIN_FOUR = ("def level(x):\n    if x <= 0:\n        return (float('nan'), float('nan'), False, 'x<=0')\n"
             "    return (2.0 * x, 0.5 * x, True, '')\n")
REF_TWO = "def level(x):\n    if x <= 0:\n        return (float('nan'), 0.25)\n    return (2.0 * x, 0.5 * x)\n"


def test_extra_trailing_items_are_named_not_a_disagreement(tmp_path):
    inputs = [{"x": 1.0}, {"x": 2.0}]
    rows = _script_rows(tmp_path, MAIN_FOUR, REF_TWO, inputs)
    v = si.judge_rows(rows, inputs, si.REL)
    assert v["status"] == si.AGREE and not v["disagreements"] and v["compared"] == 2
    assert "only the first version returns items 3 and 4; not checked by the other version" in v["shape_notes"][0]


def test_a_shared_item_that_differs_is_still_a_disagreement_beside_extra_items(tmp_path):
    ref = "def level(x):\n    return (2.5 * x, 0.5 * x)\n"
    inputs = [{"x": 1.0}]
    rows = _script_rows(tmp_path, MAIN_FOUR, ref, inputs)
    v = si.judge_rows(rows, inputs, si.REL)
    assert v["status"] == si.DISAGREE and v["disagreements"][0]["kind"] == "value"


def test_a_series_of_another_length_is_still_a_disagreement(tmp_path):
    main = "def level(x):\n    return [x, x, x]\n"
    ref = "def level(x):\n    return [x, x]\n"
    inputs = [{"x": 1.0}]
    v = si.judge_rows(_script_rows(tmp_path, main, ref, inputs), inputs, si.REL)
    assert v["status"] == si.DISAGREE


def test_a_failure_one_version_reports_where_the_other_returns_a_number_is_a_disagreement(tmp_path):
    # NaN from one version where the other returns a number is a different answer on that input, whatever else agrees
    inputs = [{"x": 1.0}, {"x": -1.0}]
    v = si.judge_rows(_script_rows(tmp_path, MAIN_FOUR, REF_TWO, inputs), inputs, si.REL)
    assert v["status"] == si.DISAGREE and [d["inputs"] for d in v["disagreements"]] == [{"x": -1.0}]

# --- the tolerance of the comparison: the plan example's own -----------------------------------------------------------------


def _spec_with(example: dict | None = None) -> fs.Spec:
    card = {"id": "S1", "name": "fit", "example": example} if example is not None else {"id": "S1", "name": "fit"}
    return fs.Spec(name="fit_rate", signature="def fit_rate(t, c):", purpose="fit", equation="S1", kind="step", card=card)


def test_the_tolerance_is_the_one_the_plan_example_states_in_the_mode_it_states():
    rel = si.tolerance_for(_spec_with({"method": "bisection", "tolerance": 1e-2, "tolerance_mode": "relative"}), {})
    assert (rel.rel, rel.abs) == (1e-2, 0.0)
    absolute = si.tolerance_for(_spec_with({"method": "bisection", "tolerance": 0.01, "tolerance_mode": "absolute"}), {})
    assert (absolute.rel, absolute.abs) == (0.0, 0.01)
    # a stated tolerance counts without a method too, and tighter than any floor of FI's own
    tight = si.tolerance_for(_spec_with({"tolerance": 1e-9, "tolerance_mode": "relative"}), {})
    assert (tight.rel, tight.abs) == (1e-9, 0.0)
    assert "states" in tight.basis


def test_an_example_that_states_no_tolerance_is_held_to_round_off_whatever_constants_it_writes():
    none = si.tolerance_for(_spec_with({"untestable": "arrays"}), {})
    assert none.rel == 1e-6 and none.abs == 0.0 and "no tolerance" in none.basis
    assert si.tolerance_for(_spec_with(), None).rel == 1e-6
    # a rounded-looking constant (1.5) and a named method with no tolerance do not loosen it
    for example in ({"expected_formula": "1.5 * x"}, {"method": "bisection", "expected_formula": "0.61 * x"}):
        tol = si.tolerance_for(_spec_with(example), {})
        assert tol.rel == 1e-6
        gap = [{"main": 100.0, "ref": 100.0 * (1 + 2e-3)}]
        assert si.judge_rows(gap, [{"x": 1.0}], tol.rel, abs_tol=tol.abs)["status"] == si.DISAGREE


def test_two_versions_that_differ_by_a_gap_the_old_floor_allowed_now_disagree():
    inputs = [{"t": [1.0]}]
    gap = [{"main": 100.0, "ref": 100.0 * (1 + 5e-4)}]  # 5e-4 relative: inside the old fixed 1e-3
    tol = si.tolerance_for(_spec_with({"untestable": "arrays"}), {})
    assert si.judge_rows(gap, inputs, 1e-3)["status"] == si.AGREE  # the failing input, on the old floor
    assert si.judge_rows(gap, inputs, tol.rel, abs_tol=tol.abs)["status"] == si.DISAGREE
    same = [{"main": 100.0, "ref": 100.0 * (1 + 1e-9)}]  # round-off level still agrees
    assert si.judge_rows(same, inputs, tol.rel, abs_tol=tol.abs)["status"] == si.AGREE


def test_an_absolute_tolerance_of_the_example_is_applied_as_absolute():
    inputs = [{"t": [1.0]}]
    tol = si.tolerance_for(_spec_with({"method": "scan", "tolerance": 0.01, "tolerance_mode": "absolute"}), {})
    inside = [{"main": 100.0, "ref": 100.009}]  # a relative gap of 9e-5, an absolute 0.009
    outside = [{"main": 100.0, "ref": 100.09}]  # the old code held both to 1e-3 relative and passed this one
    assert si.judge_rows(inside, inputs, tol.rel, abs_tol=tol.abs)["status"] == si.AGREE
    assert si.judge_rows(outside, inputs, tol.rel, abs_tol=tol.abs)["status"] == si.DISAGREE
    assert si.judge_rows(outside, inputs, 1e-3)["status"] == si.AGREE  # old behaviour, shown
    zero = [{"main": 0.0, "ref": 0.004}]
    assert si.judge_rows(zero, inputs, tol.rel, abs_tol=tol.abs)["status"] == si.AGREE


def test_a_solver_level_gap_is_no_disagreement_when_the_example_states_the_solvers_tolerance():
    inputs = [{"t": [1.0]}]
    tol = si.tolerance_for(_spec_with({"method": "least squares", "tolerance": 1e-3, "tolerance_mode": "relative"}), {})
    benign = [{"main": [0.00246142, 0.000955612], "ref": [0.00246148, 0.000955512]}]  # gaps of 2e-5 and 1e-4
    assert si.judge_rows(benign, inputs, tol.rel, abs_tol=tol.abs)["status"] == si.AGREE
    planted = [{"main": [1.0, 2.0], "ref": [1.0, 2.0 * 1.01]}]
    assert si.judge_rows(planted, inputs, tol.rel, abs_tol=tol.abs)["status"] == si.DISAGREE


def test_nan_or_infinity_against_a_number_is_a_disagreement_at_any_tolerance():
    tol = si.tolerance_for(_spec_with(), {}).rel
    inputs = [{"t": [1.0]}]
    assert si.judge_rows([{"main": float("nan"), "ref": 0.5}], inputs, tol)["status"] == si.DISAGREE
    assert si.judge_rows([{"main": {"f": "nan"}, "ref": 0.5}], inputs, tol)["status"] == si.DISAGREE
    assert si.judge_rows([{"main": 0.5, "ref": {"f": "inf"}}], inputs, tol)["status"] == si.DISAGREE


class _ToTheWriter(BaseException):
    """What agent mode raises from ``repair_main`` (core/agent_build.py::RepairForAgent): the code's writer is told."""


def test_a_repair_sent_to_the_code_writer_leaves_nothing_pending_and_the_next_pass_judges_its_code(tmp_path):
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()

    async def repair_main(name, problem, cases):
        raise _ToTheWriter()

    s = build(root, fake, [spec_for(proto)], proto, repair_main=repair_main, repair_by_writer=True)
    with pytest.raises(_ToTheWriter):
        asyncio.run(s.run_all())
    rec = si.load(root)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == si.WORKING and "pending" not in e and "repair_pending" not in e and "adjudication" not in e
    assert e["sent_to_writer"] == 1 and rec["calls"] == 2  # the write and the judge; the repair was never a request
    assert not any((root / si.DIR).glob("*.orig.py"))
    assert rec["code_sha"] == si.HANDED_TO_WRITER  # every function is compared again on the writer's code
    # The writer fixes its function; the next pass compares it with the same second version (no new write) and does
    # not put the old version back.
    (root / "code" / "pkg" / "model.py").write_text(GOOD_MAIN, encoding="utf-8")
    s2 = build(root, Fake(write=[], adjudicate=[]), [spec_for(proto)], proto)
    rec2 = asyncio.run(s2.run_all())
    assert rec2["functions"]["activation_energy"]["status"] == "agree" and rec2["calls"] == 2
    assert (root / "code" / "pkg" / "model.py").read_text(encoding="utf-8") == GOOD_MAIN


def test_a_finding_goes_to_the_writer_even_when_no_request_is_left_for_a_repair_of_fi_s_own(tmp_path):
    """The judge's request took the last one the step may make: a repair FI writes needs one more and is not made, but
    handing the finding to the code's writer sends no request of FI's, so it still goes."""
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()
    (root / si.DIR).mkdir(parents=True, exist_ok=True)
    (root / si.RECORD).write_text(json.dumps({"calls": si.max_calls_for(si.MAX_KEY) - 2}), encoding="utf-8")
    told = []

    async def repair_main(name, problem, cases):
        told.append(name)
        raise _ToTheWriter()

    with pytest.raises(_ToTheWriter):
        asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_main=repair_main, repair_by_writer=True).run_all())
    assert told == ["activation_energy"]


def test_after_a_finding_went_to_the_writer_a_function_judged_before_is_compared_again(tmp_path):
    """A pass that handed one function's finding to the writer stopped before the others: their verdicts are about the
    code before, so the next pass compares them again even when the writer left the file as it was."""
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    (root / si.DIR).mkdir(parents=True, exist_ok=True)
    (root / si.DIR / "activation_energy.py").write_text(GOOD_REF, encoding="utf-8")
    (root / si.RECORD).write_text(json.dumps({"calls": 2, "code_sha": si.HANDED_TO_WRITER, "functions": {
        "activation_energy": {"status": "agree", "rounds": 1, "inputs_tried": 0, "disagreements": [], "why": "judged before"}}}),
        encoding="utf-8")
    rec = asyncio.run(build(root, Fake(write=[], adjudicate=[]), [spec_for(proto)], proto, repair_by_writer=True).run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and e["why"] != "judged before" and e["inputs_tried"] > 0
    assert rec["code_sha"] != si.HANDED_TO_WRITER and rec["calls"] == 2


def test_a_pass_on_changed_code_cut_short_leaves_the_record_stale_for_the_next_one(tmp_path, monkeypatch):
    """The code changed since the functions were judged; a pass that stops before reaching them keeps the old
    fingerprint, so the next pass still compares them again (with the new one saved, it would reuse their verdicts)."""
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    (root / si.DIR).mkdir(parents=True, exist_ok=True)
    (root / si.DIR / "activation_energy.py").write_text(GOOD_REF, encoding="utf-8")
    (root / si.RECORD).write_text(json.dumps({"calls": 2, "code_sha": "the code before", "functions": {
        "activation_energy": {"status": "agree", "rounds": 1, "inputs_tried": 0, "disagreements": [], "why": "judged before"}}}),
        encoding="utf-8")
    s = build(root, Fake(write=[], adjudicate=[]), [spec_for(proto)], proto)

    async def stopped(spec, entry):
        raise asyncio.CancelledError()

    monkeypatch.setattr(s, "_one", stopped)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(s.run_all())
    assert si.load(root)["code_sha"] == "the code before"
    rec = asyncio.run(build(root, Fake(write=[], adjudicate=[]), [spec_for(proto)], proto).run_all())
    assert rec["functions"]["activation_energy"]["why"] != "judged before" and rec["code_sha"] == si._sha(root / "code" / "pkg" / "model.py")


def test_a_repair_of_fi_s_own_cut_short_keeps_what_a_resume_needs_to_undo_it(tmp_path):
    """Without a writer to hand the finding to, FI repairs the function itself; a run cancelled in the middle of that
    repair keeps the saved original and the pending mark, so a resume puts the original back."""
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()

    async def repair_main(name, problem, cases):
        (root / "code" / "pkg" / "model.py").write_text(GOOD_MAIN.replace("8.314", "8.0"), encoding="utf-8")
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_main=repair_main).run_all())
    e = si.load(root)["functions"]["activation_energy"]
    assert e.get("repair_pending") is True and list((root / si.DIR).glob("*.orig.py"))


# --- the study's clock: the pass keeps inside a budget when the study has a deadline ------------------------------------------

PAIR_MAIN = "def a(x=2.0):\n    return 2.0 * x\n\n\ndef b(x=2.0):\n    return 3.0 * x\n"
PAIR_REF_A = "def a(x=2.0):\n    return x + x\n"
PAIR_REF_B = "def b(x=2.0):\n    return x * 3.0\n"
NOT_COMPARED = "not compared: the study's time was kept for its run"


def _pair():
    specs = [fs.Spec(name="a", signature="def a(x=2.0):", purpose="double", equation="E1"),
             fs.Spec(name="b", signature="def b(x=2.0):", purpose="triple", equation="E2")]
    return specs, _dep_protocol()


def test_a_pass_with_none_of_its_time_left_compares_nothing_and_never_agrees(tmp_path):
    specs, proto = _pair()
    root = make_quest(tmp_path, PAIR_MAIN)
    ran = []

    async def run(argv, limit_s=None):
        ran.append(limit_s)
        return 0, "", ""

    s = build(root, Fake(), specs, proto, time_budget_s=0.0)
    s.run = run
    rec = asyncio.run(s.run_all())
    assert ran == [] and s.chat.__self__.count() == 0, "no comparison and no request is made"
    for name in ("a", "b"):
        e = rec["functions"][name]
        assert e["status"] == "unconfirmed" and e["why"] == NOT_COMPARED and not e.get("recheck")
        assert e["limitation"]
    assert len(si.limitations(rec)) == 2


def test_a_budget_under_the_comparison_limit_still_compares_functions_whose_comparison_fits(tmp_path):
    """A pass budget of 130 s (a quarter of about 9 minutes left), under the comparison's 180 s limit: two functions whose
    comparisons take a second or two are written and compared, each run held to what is left, and their measured
    comparison time is kept. The fixed 180 s reserve once cut both before anything ran."""
    specs, proto = _pair()
    root = make_quest(tmp_path, PAIR_MAIN)
    real, limits = make_run(root), []
    fake = Fake(write=[fenced(PAIR_REF_A), fenced(PAIR_REF_B)])
    s = build(root, fake, specs, proto, time_budget_s=130.0)

    async def run(argv, limit_s=None):
        limits.append(limit_s)
        return await real(argv)

    s.run = run
    rec = asyncio.run(s.run_all())
    assert fake.count("second_impl") == 2 and len(limits) == 2
    # the time left is a difference of clock readings, so it may round a hair over the budget
    assert all(x is not None and x <= 130.0 + 1e-6 for x in limits), limits
    for name in ("a", "b"):
        e = rec["functions"][name]
        assert e["status"] == "agree" and not e.get("time_cut"), e
        assert 0 < e["compare_s"] < 130.0


def test_a_function_whose_measured_comparison_is_longer_than_what_is_left_is_not_started(tmp_path):
    """The planted slow function: an earlier pass measured its comparison at 500 s (stopped there, not finished). A pass
    with 200 s compares the fast function and never starts the slow one: no request, no run; it ends unconfirmed (never
    agreeing), said in the limitations, and a later pass with the time takes it up again."""
    specs, proto = _pair()
    root = make_quest(tmp_path, PAIR_MAIN)
    si.save(root, {"functions": {"b": {"status": "unconfirmed", "rounds": 0, "inputs_tried": 0, "disagreements": [],
                                       "same_family": None, "compare_s": 500.0, "recheck": True,
                                       "why": "the comparison could not be run here (timed out)"}}, "calls": 0})
    (root / si.DIR).mkdir(parents=True, exist_ok=True)
    (root / si.DIR / "b.py").write_text(PAIR_REF_B, encoding="utf-8")  # written by that pass
    real, ran = make_run(root), []
    fake = Fake(write=[fenced(PAIR_REF_A)])
    s = build(root, fake, specs, proto, time_budget_s=200.0)

    async def run(argv, limit_s=None):
        ran.append(argv)
        return await real(argv)

    s.run = run
    rec = asyncio.run(s.run_all())
    assert fake.count("second_impl") == 1 and len(ran) == 1, "only the fast function is written and compared"
    assert rec["functions"]["a"]["status"] == "agree"
    e = rec["functions"]["b"]
    assert e["status"] == "unconfirmed" and e["why"] == NOT_COMPARED and e.get("time_cut") and e["limitation"]
    assert e["compare_s"] == 500.0, "the measured cost is kept for the next pass"
    rec = asyncio.run(build(root, Fake(), specs, proto, time_budget_s=1000.0).run_all())
    assert rec["functions"]["b"]["status"] == "agree"


def test_a_slow_function_met_first_is_stopped_at_the_budget_and_not_started_again_without_its_time(tmp_path):
    """A slow function FI has never timed is started (nothing measured says it will not fit), its run is held to what is
    left and stopped there: it ends unconfirmed, never agreeing, and the time it ran is kept. The next pass, with less
    time than that, does not start it."""
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    limits = []

    async def slow_run(argv, limit_s=None):
        limits.append(limit_s)
        await asyncio.sleep(min(float(limit_s), 30.0))
        return -1, "", "(timed out)"

    s = build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto, time_budget_s=3.0)
    s.run = slow_run
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and e["status"] != "agree" and e["limitation"]
    assert e.get("time_cut") and e.get("recheck"), "a run stopped at the end of the budget is a time cut"
    assert limits and all(x <= 3.0 + 1e-6 for x in limits)
    assert e["compare_s"] >= 2.0
    ran = []

    async def counted(argv, limit_s=None):
        ran.append(argv)
        return -1, "", "(timed out)"

    s = build(root, Fake(), [spec_for(proto)], proto, time_budget_s=1.0)
    s.run = counted
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert ran == [] and e["status"] == "unconfirmed" and e["why"] == NOT_COMPARED and e.get("time_cut")


def test_a_measurement_cut_at_the_budget_never_lowers_an_earlier_one(tmp_path):
    """Known-answer runs measured at 100 s, then cut by a later pass's budget after 99 s: 99 s is only a lower bound of
    what they need, so 100 s is kept (the pass after would otherwise start them with 102 s and be cut again). A
    measurement that ends inside the budget replaces the earlier one."""
    proto = protocol()
    root = make_quest(tmp_path, GOOD_MAIN)
    s = build(root, Fake(), [spec_for(proto)], proto, time_budget_s=1.0)
    s._budget_end = time.monotonic()  # the budget is spent
    entry = {"known_value_s": 100.0, "compare_s": 2.0}
    s._measured(entry, "known_value_s", time.monotonic() - 99.0)
    assert entry["known_value_s"] == 100.0
    s._measured(entry, "compare_s", time.monotonic() - 4.0)
    assert entry["compare_s"] == 4.0, "longer than before: kept"
    s._budget_end = time.monotonic() + 500.0  # time left: the run ended on its own
    s._measured(entry, "known_value_s", time.monotonic() - 30.0)
    assert entry["known_value_s"] == 30.0


def test_the_repairs_own_checks_are_held_to_the_budget_and_a_cut_repair_is_undone(tmp_path):
    """The judge finds the first version wrong with little of the budget left; the repair is written, but its own tests
    hang: they are stopped at the end of the budget, the repair is undone and the difference stays open, said as a time
    cut. Before, the tests ran 30 s past a budget of a few seconds and the repair was kept."""
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()

    async def repair_main(name, problem, cases):
        (root / "code" / "pkg" / "model.py").write_text(GOOD_MAIN, encoding="utf-8")
        return True

    async def still_passes(name):
        await asyncio.sleep(30.0)
        return True

    s = build(root, fake, [spec_for(proto)], proto, repair_main=repair_main, still_passes=still_passes,
              time_budget_s=15.0)
    began = time.monotonic()
    rec = asyncio.run(s.run_all())
    assert time.monotonic() - began < 25.0, "the pass ends at its budget"
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and e.get("time_cut") and e["disagreements"] and e["limitation"]
    assert (root / "code" / "pkg" / "model.py").read_text(encoding="utf-8") == MUTANT_MAIN, "the repair is undone"


def test_a_setup_time_that_is_not_a_number_does_not_break_the_comparison(tmp_path):
    """The recorded setup trial's duration is not a number: the comparison runs with no time added for it (as the
    estimate reads it), instead of failing on it and ending unconfirmed."""
    study = "def run_trial(cell, trial_id, seed):\n    raise RuntimeError('no')\n"
    proto = protocol(example=False)
    root = make_quest(tmp_path, "def activation_energy(slope):\n    return -slope * 8.314\n")
    (root / "code" / "simulate.py").write_text(study, encoding="utf-8")
    (root / ".fi" / "second_impl").mkdir(parents=True)
    record = {"cases": {"activation_energy": [{"slope": 2.0}]}, "ran": [0],
              "setup": {"entry": "run_trial", "cell": {}, "kind": "scan", "thresholds": {}, "seed": 1,
                        "duration_s": "unknown"}}
    (root / si.CAPTURED).write_text(json.dumps(record), encoding="utf-8")
    s = build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto, captured=record["cases"])
    real, extra = make_run(root), []

    async def run(argv, extra_s=0.0):
        extra.append(extra_s)
        return await real(argv)

    s.run = run
    e = asyncio.run(s.run_all())["functions"]["activation_energy"]
    assert e["status"] == "agree" and extra == [0.0]


def test_a_difference_left_open_is_not_compared_again_by_a_pass_with_less_time_than_its_measured_cost(tmp_path):
    """A difference left open for time, whose comparison (2 s) and the known-answer runs it led to (298 s) took 300 s: a
    later pass with 100 s on the same code does not compare it again (it would spend the 100 s and end where it was); the
    difference stays open as recorded."""
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    (root / si.DIR).mkdir(parents=True, exist_ok=True)
    (root / si.DIR / "activation_energy.py").write_text(BAD_REF, encoding="utf-8")
    cases = [{"input": {"slope": 1.0}, "main": -8.314, "reference": 8.314}]
    entry = {"status": "unresolved", "rounds": 0, "inputs_tried": 4, "disagreements": cases, "same_family": None,
             "compare_s": 2.0, "known_value_s": 298.0, "time_cut": True,
             "limitation": "Two independently written versions differ.",
             "why": "the two versions differ; not judged: the study's time was kept for its run"}
    si.save(root, {"functions": {"activation_energy": dict(entry)}, "calls": 1, "code_sha": si._sha(root / "code" / "pkg" / "model.py")})
    ran, later = [], Fake()
    s = build(root, later, [spec_for(proto)], proto, time_budget_s=100.0)

    async def run(argv, limit_s=None):
        ran.append(argv)
        return 0, "", ""

    s.run = run
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert ran == [] and later.count() == 0
    assert e["status"] == "unresolved" and e["disagreements"] == cases and e["limitation"] == entry["limitation"]


def test_a_difference_in_code_changed_since_is_compared_again_when_its_comparison_fits(tmp_path):
    """The first version changed since the difference was found (a repair): the difference is about other code, so only
    the comparison's own measured 2 s counts, not the 56 s of known-answer runs the old difference led to. A pass with
    35 s compares it again."""
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    (root / si.DIR).mkdir(parents=True, exist_ok=True)
    (root / si.DIR / "activation_energy.py").write_text(GOOD_REF, encoding="utf-8")
    cases = [{"input": {"slope": 1.0}, "main": -8.314, "reference": 8.314}]
    entry = {"status": "unresolved", "rounds": 1, "inputs_tried": 4, "disagreements": cases, "same_family": None,
             "compare_s": 2.0, "known_value_s": 55.8, "time_cut": True,
             "limitation": "Two independently written versions differ.",
             "why": "the two versions differ; not judged: the study's time was kept for its run"}
    si.save(root, {"functions": {"activation_energy": entry}, "calls": 1, "code_sha": "code before the repair"})
    real, ran = make_run(root), []
    s = build(root, Fake(), [spec_for(proto)], proto, time_budget_s=35.0)

    async def run(argv, limit_s=None):
        ran.append(limit_s)
        return await real(argv)

    s.run = run
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert len(ran) == 1 and e["status"] == "agree" and not e.get("time_cut"), e


def test_a_function_with_no_inputs_says_so_on_a_pass_with_no_time_left(tmp_path):
    """A function FI has no inputs for runs nothing: on a pass with no time left it ends for that reason, not as one cut
    for time."""
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    spec = spec_for(proto)
    s = build(root, Fake(), [spec], proto, time_budget_s=0.0)
    s._inputs_problem = lambda _spec: "the plan gives no example inputs to call it with"
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and e["why"] == "the plan gives no example inputs to call it with"
    assert not e.get("time_cut")


def test_a_function_with_no_inputs_and_a_second_version_already_written_says_so_with_no_time_left(tmp_path):
    """A second version an earlier pass wrote does not change it: with no inputs the comparison runs nothing, so a pass
    with no time left ends it for that reason, not as one cut for time."""
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    spec = spec_for(proto)
    (root / si.DIR).mkdir(parents=True, exist_ok=True)
    (root / si.DIR / "activation_energy.py").write_text(GOOD_REF, encoding="utf-8")
    s = build(root, Fake(), [spec], proto, time_budget_s=0.0)
    s._inputs_problem = lambda _spec: "the plan gives no example inputs to call it with"
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and e["why"] == "the plan gives no example inputs to call it with"
    assert not e.get("time_cut")


def test_the_rest_of_a_stopped_comparison_reads_a_setup_time_that_is_not_a_number_as_none(tmp_path):
    """A comparison stopped after some inputs is run once more for the rest; a recorded setup time that is not a number
    adds nothing to that run's limit (as the first run reads it), instead of failing the retry."""
    proto = protocol()
    root = make_quest(tmp_path, GOOD_MAIN)
    (root / "code" / "simulate.py").write_text("def run_trial(cell, trial_id, seed):\n    return {}\n", encoding="utf-8")
    (root / ".fi" / "second_impl").mkdir(parents=True)
    setup = {"entry": "run_trial", "cell": {}, "kind": "scan", "thresholds": {}, "seed": 1, "duration_s": "unknown"}
    (root / si.CAPTURED).write_text(json.dumps({"cases": {}, "ran": [0], "setup": setup}), encoding="utf-8")
    s = build(root, Fake(), [spec_for(proto)], proto, more_time_s=10_000.0)
    extra = []

    async def run(argv, extra_s=0.0):
        extra.append(extra_s)
        return 0, "", ""

    s.run = run
    partial = {"rows": [{"i": 0}], "t": [2.0], "setup": "ok"}
    got = asyncio.run(s._compare_the_rest(spec_for(proto), {}, partial, 3, [], [], {}, "code/simulate.py", setup,
                                          root / ".fi" / "second_impl" / "in.json"))
    assert got == partial and len(extra) == 1 and extra[0] == pytest.approx(2.0 * 2 * si.RETRY_MARGIN)


def test_an_ample_budget_still_sends_a_wrong_first_version_to_the_judge(tmp_path):
    fake = Fake(write=[fenced(BAD_REF)], adjudicate=[verdict("card_ambiguous", "units are not stated")])
    root, s, rec = run_it(tmp_path, fake, time_budget_s=10_000.0)
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and rec["calls"] == 2 and fake.count("second_impl.adjudicate") == 1
    assert e["disagreements"]


def test_no_budget_calls_run_without_a_limit(tmp_path):
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    real, seen = make_run(root), []

    async def run(argv, limit_s=None):
        seen.append(limit_s)
        return await real(argv)

    s = build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto)
    s.run = run
    rec = asyncio.run(s.run_all())
    assert seen and all(v is None for v in seen) and rec["functions"]["activation_energy"]["status"] == "agree"


def test_a_time_cut_first_undoes_a_repair_an_earlier_pass_left_unjudged(tmp_path):
    """A pass cut for time never leaves an untested repair of the first version in the code: it is undone first. The
    difference found in the code put back stays open (unresolved), never "not compared"."""
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()

    async def repair_main(name, problem, cases):
        (root / "code" / "pkg" / "model.py").write_text(GOOD_MAIN.replace("8.314", "8.0"), encoding="utf-8")
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_main=repair_main).run_all())
    rec = asyncio.run(build(root, Fake(), [spec_for(proto)], proto, time_budget_s=0.0).run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and e.get("time_cut") and e["disagreements"] and not e.get("repair_pending")
    assert e["why"] != NOT_COMPARED and e["limitation"].startswith("Two independently written versions")
    assert (root / "code" / "pkg" / "model.py").read_text(encoding="utf-8") == MUTANT_MAIN
    assert not list((root / si.DIR).glob("*.orig.py"))


def test_a_function_cut_for_time_is_compared_by_a_later_pass_that_has_the_time(tmp_path):
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    rec = asyncio.run(build(root, Fake(), [spec_for(proto)], proto, time_budget_s=0.0).run_all())
    assert rec["functions"]["activation_energy"]["why"] == NOT_COMPARED and rec["functions"]["activation_energy"].get("time_cut")
    rec = asyncio.run(build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(proto)], proto).run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and not e.get("time_cut")


def test_a_difference_found_with_no_time_left_to_judge_stays_open_and_is_not_judged(tmp_path):
    """Less is left than the function's comparison took, so a verdict could not be compared again: not judged."""
    import time

    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    real = make_run(root)
    fake = Fake(write=[fenced(BAD_REF)], adjudicate=[verdict("card_ambiguous", "units are not stated")])
    s = build(root, fake, [spec_for(proto)], proto, time_budget_s=1000.0)

    async def run(argv, limit_s=None):
        await asyncio.sleep(0.6)  # the comparison takes at least 0.6 s
        out = await real(argv)
        s._budget_end = time.monotonic() + 0.2  # under what it took is left
        return out

    s.run = run
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and e["disagreements"] and e["limitation"] and e.get("time_cut")
    assert fake.count("second_impl.adjudicate") == 0
    # a later pass with the time asks the judge
    fake2 = Fake(write=[], adjudicate=[verdict("card_ambiguous", "units are not stated")])
    rec = asyncio.run(build(root, fake2, [spec_for(protocol())], protocol()).run_all())
    assert fake2.count("second_impl.adjudicate") == 1 and not rec["functions"]["activation_energy"].get("time_cut")


# --- a single request held to the pass's time budget --------------------------------------------------------------------


class SlowFake(Fake):
    """A fake model whose requests to ``slow`` take ``delay`` seconds (it takes no deadline of its own)."""

    def __init__(self, *, slow: str, delay: float = 20.0, **kw):
        super().__init__(**kw)
        self.slow, self.delay = slow, delay

    async def chat(self, node, messages):
        if node == self.slow:
            self.prompts.append((node, messages[0]["content"]))
            await asyncio.sleep(self.delay)
            return self.replies[node].pop(0)
        return await super().chat(node, messages)


def _short_budget_after_the_comparison(s, root, left_s: float):
    """A run that compares for real, then leaves ``left_s`` of the pass's budget, plus twice what the run took when
    ``left_s`` is positive (more than the comparison's measured cost, so the judge is still asked)."""
    import time

    real = make_run(root)

    async def run(argv, limit_s=None):
        began = time.monotonic()
        out = await real(argv)
        took = time.monotonic() - began
        s._budget_end = time.monotonic() + left_s + (2.0 * took if left_s > 0 else 0.0)
        return out

    return run


def test_a_second_version_still_being_written_when_the_pass_time_is_spent_is_stopped_and_never_agrees(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr(si, "COMPARE_BASE_S", 0.2)
    fake = SlowFake(slow="second_impl", write=[fenced(GOOD_REF)])
    began = time.monotonic()
    root, s, rec = run_it(tmp_path, fake, time_budget_s=1.5)
    assert time.monotonic() - began < 15.0, "the write was stopped at the budget, not answered after 20 s"
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and e["why"] == NOT_COMPARED and e.get("time_cut") and "pending" not in e
    assert rec["calls"] == 1
    # a later pass with the time writes it and compares
    rec = asyncio.run(build(root, Fake(write=[fenced(GOOD_REF)]), [spec_for(protocol())], protocol()).run_all())
    assert rec["functions"]["activation_energy"]["status"] == "agree"


def test_a_judgement_still_running_when_the_pass_time_is_spent_leaves_the_difference_open(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "COMPARE_BASE_S", 0.2)
    fake = SlowFake(slow="second_impl.adjudicate", write=[fenced(BAD_REF)], adjudicate=[verdict("main_wrong")])
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    s = build(root, fake, [spec_for(proto)], proto, time_budget_s=10_000.0)
    s.run = _short_budget_after_the_comparison(s, root, 1.0)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and e.get("time_cut") and e["disagreements"] and "pending" not in e
    assert "not judged" in e["why"] and "adjudication" not in e, "a stopped judgement is never read as a verdict"
    assert fake.count("second_impl.adjudicate") == 1


def test_a_repair_still_running_when_the_pass_time_is_spent_is_undone(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "COMPARE_BASE_S", 0.2)
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()

    async def repair_main(name, problem, cases):
        (root / "code" / "pkg" / "model.py").write_text(GOOD_MAIN.replace("8.314", "8.0"), encoding="utf-8")
        await asyncio.sleep(20.0)
        return True

    s = build(root, fake, [spec_for(proto)], proto, repair_main=repair_main, time_budget_s=10_000.0)
    s.run = _short_budget_after_the_comparison(s, root, 1.5)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and e.get("time_cut") and not e.get("repair_pending") and "pending" not in e
    assert (root / "code" / "pkg" / "model.py").read_text(encoding="utf-8") == MUTANT_MAIN, "the repair is undone"
    assert not list((root / si.DIR).glob("*.orig.py"))


def test_each_request_is_given_what_is_left_of_the_pass_budget_and_none_without_one(tmp_path):
    seen = []

    class Deadlined(Fake):
        async def chat(self, node, messages, deadline_s=None):
            seen.append(deadline_s)
            return await super().chat(node, messages)

    run_it(tmp_path / "a", Deadlined(write=[fenced(GOOD_REF)]), time_budget_s=10_000.0)
    assert len(seen) == 1 and seen[0] is not None and 9_000.0 < seen[0] <= 10_000.0
    seen.clear()
    run_it(tmp_path / "b", Deadlined(write=[fenced(GOOD_REF)]))
    assert seen == [None]


def test_a_rewrite_of_the_second_version_stopped_for_time_keeps_the_difference_found_open(tmp_path, monkeypatch):
    """The versions differ, the judge finds the second one wrong, and its rewrite is still running when the pass's time
    is spent: the difference already found stays open (unresolved) and is in the limitation, never "not compared"."""
    monkeypatch.setattr(si, "COMPARE_BASE_S", 0.2)

    class SlowRewrite(Fake):
        async def chat(self, node, messages):
            if node == "second_impl" and self.count("second_impl") >= 1:  # the second request to write: the rewrite
                self.prompts.append((node, messages[0]["content"]))
                await asyncio.sleep(20.0)
                return self.replies[node].pop(0)
            return await super().chat(node, messages)

    fake = SlowRewrite(write=[fenced(BAD_REF), fenced(GOOD_REF)],
                       adjudicate=[verdict("reference_wrong", "the sign is missing")])
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    s = build(root, fake, [spec_for(proto)], proto, time_budget_s=10_000.0)
    s.run = _short_budget_after_the_comparison(s, root, 3.0)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert fake.count("second_impl.adjudicate") == 1 and fake.count("second_impl") >= 2, "judged, then the rewrite asked"
    assert e["status"] == "unresolved" and e.get("time_cut") and e["disagreements"] and "pending" not in e
    assert e["why"] != NOT_COMPARED and "rewrite was stopped" in e["why"]
    assert e["limitation"].startswith("Two independently written versions"), "the difference is in the limitation"


def test_a_difference_left_open_for_time_stays_open_in_a_later_pass_with_no_time_either(tmp_path, monkeypatch):
    """A pass that ended with a difference open for lack of time, followed by one with too little time to compare
    again (the code unchanged): the difference stays as it was recorded, never turned into "not compared"."""
    monkeypatch.setattr(si, "COMPARE_BASE_S", 0.2)
    fake = SlowFake(slow="second_impl.adjudicate", write=[fenced(BAD_REF)], adjudicate=[verdict("main_wrong")])
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    s = build(root, fake, [spec_for(proto)], proto, time_budget_s=10_000.0)
    s.run = _short_budget_after_the_comparison(s, root, 1.0)
    first = asyncio.run(s.run_all())["functions"]["activation_energy"]
    assert first["status"] == "unresolved" and first.get("time_cut") and first["disagreements"]
    later = Fake()
    rec = asyncio.run(build(root, later, [spec_for(proto)], proto, time_budget_s=0.0).run_all())
    e = rec["functions"]["activation_energy"]
    assert later.count() == 0 and e["status"] == "unresolved" and e.get("time_cut"), e
    assert e["disagreements"] == first["disagreements"] and e["limitation"] == first["limitation"]


def test_a_difference_found_stays_open_when_no_time_is_left_to_compare_the_rewritten_second_version(tmp_path, monkeypatch):
    """The judge finds the second version wrong, its rewrite comes back, and no time is left to compare it: the
    difference found stays open (unresolved, in the limitation), never "not compared"."""
    import time

    monkeypatch.setattr(si, "COMPARE_BASE_S", 0.2)
    holder = {}

    class RewriteSpendsTheTime(Fake):
        async def chat(self, node, messages):
            reply = await super().chat(node, messages)
            if node == "second_impl" and self.count("second_impl") == 2:  # the rewrite: back, with the time spent
                holder["s"]._budget_end = time.monotonic() + 0.05
            return reply

    fake = RewriteSpendsTheTime(write=[fenced(BAD_REF), fenced(GOOD_REF)],
                                adjudicate=[verdict("reference_wrong", "the sign is missing")])
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    s = holder["s"] = build(root, fake, [spec_for(proto)], proto, time_budget_s=10_000.0)
    s.run = _short_budget_after_the_comparison(s, root, 5.0)
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert fake.count("second_impl") == 2 and fake.count("second_impl.adjudicate") == 1
    assert e["status"] == "unresolved" and e.get("time_cut") and e["disagreements"], e
    assert e["why"] != NOT_COMPARED and e["limitation"].startswith("Two independently written versions")


def test_a_comparison_that_ends_after_the_pass_time_is_never_an_agreement(tmp_path, monkeypatch):
    monkeypatch.setattr(si, "COMPARE_BASE_S", 0.2)
    root = make_quest(tmp_path, GOOD_MAIN)
    proto = protocol()
    fake = Fake(write=[fenced(GOOD_REF)])
    s = build(root, fake, [spec_for(proto)], proto, time_budget_s=10_000.0)
    s.run = _short_budget_after_the_comparison(s, root, -1.0)  # the run ends after the pass's time
    rec = asyncio.run(s.run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unconfirmed" and e.get("time_cut") and e["why"] == NOT_COMPARED, e


# --- agent mode: a first version FI's own worked-example test holds is not sent back by a second version that misses it ------
# A made-up equation: a decay rate k = 1 / x, worked example x = 2.0 -> 0.5.

DECAY_SIG = "def decay_rate(x):"
DECAY_MAIN = "# E1\ndef decay_rate(x):\n    return 1.0 / x\n"
DECAY_MASKED = "# E1\ndef decay_rate(x):\n    return 2.0 / x ** 2\n"  # meets the example at x = 2.0, wrong everywhere else
DECAY_MISS = "def decay_rate(x):\n    return 1.0 / x ** 2\n"  # 0.25 at the example: a quantity derived from k
DECAY_MISS_AGAIN = "def decay_rate(x):\n    return 0.5 / x ** 2\n"
DECAY_RIGHT = "def decay_rate(x):\n    return 1.0 / x\n"


def decay_protocol(oracles: list | None = None) -> dict:
    proto: dict = {"model": {"summary": "decay", "equations": [
        {"id": "E1", "formula": "k = 1 / x", "role": "analyses", "source": "textbook",
         "example": {"inputs": {"x": 2.0}, "expected_formula": "1 / x"}}]}}
    if oracles:
        proto["oracles"] = oracles
    return proto


def decay_spec() -> fs.Spec:
    return fs.Spec(name="decay_rate", signature=DECAY_SIG, purpose="decay rate", equation="E1")


def equation_record(root: Path, *, tested=("E1",), failed=(), function: str = "decay_rate", module: str = "pkg.model",
                    located: bool = True, unconfirmed=()) -> None:
    """The record FI's equation test leaves (core/engine_code.py ``_equation_gate``); without ``located`` as an older FI
    left it."""
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    record = {"tested": list(tested), "failed": [{"id": e, "function": function, "status": "mismatch"} for e in failed]}
    if located:
        record["located"] = {"E1": {"module": module, "function": function}}
    if unconfirmed:
        record["unconfirmed"] = {e: {"function": function, "why": "held, not confirmed"} for e in unconfirmed}
    (root / ".fi" / "equation_tests.json").write_text(json.dumps(record), encoding="utf-8")


def agent_run(tmp_path, fake, *, main=DECAY_MAIN, proto=None, spec=None, record=True, simulate="", **kw):
    """The step in agent mode; ``(root, record, the functions whose finding went to the writer)``."""
    proto = proto or decay_protocol()
    root = make_quest(tmp_path, main)
    if simulate:
        (root / "code" / "simulate.py").write_text(simulate, encoding="utf-8")
    if record:
        equation_record(root, **(record if isinstance(record, dict) else {}))
    told: list[str] = []

    async def repair_main(name, problem, cases):
        told.append(name)
        raise _ToTheWriter()

    s = build(root, fake, [spec or decay_spec()], proto, repair_main=repair_main, repair_by_writer=True, **kw)
    try:
        asyncio.run(s.run_all())
    except _ToTheWriter:
        pass
    return root, si.load(root), told


def test_a_second_version_that_misses_the_worked_example_the_first_meets_is_rewritten_not_sent_to_the_writer(tmp_path):
    fake = Fake(write=[fenced(DECAY_MISS), fenced(DECAY_MISS_AGAIN)],
                adjudicate=[verdict("main_wrong", "the description says it returns the square"),
                            verdict("main_wrong", "the description says it returns the square")])
    root, rec, told = agent_run(tmp_path, fake)
    e = rec["functions"]["decay_rate"]
    assert told == [], "nothing goes to the code's writer"
    writes = [p for n, p in fake.prompts if n == "second_impl"]
    assert len(writes) == 2, "the second version is written again once"
    assert "plan's worked example for E1" in writes[1] and "Write it again from the equation" in writes[1]
    assert "0.5" not in writes[1], "the rewrite is never told an expected number"
    assert e["status"] == si.UNRESOLVED and not e.get("known_value") and e.get("worked_example")
    assert "reproduces it" in e["limitation"] and "worked example for E1" in e["limitation"]
    assert "description is in doubt" not in e["limitation"]
    assert "not confirmed against the source" in e["limitation"]  # no check review says E1 is the standard one
    assert (root / "code" / "pkg" / "model.py").read_text(encoding="utf-8") == DECAY_MAIN


def test_the_worked_example_is_not_said_unconfirmed_when_the_check_review_confirmed_the_equation(tmp_path):
    fake = Fake(write=[fenced(DECAY_MISS), fenced(DECAY_MISS_AGAIN)],
                adjudicate=[verdict("main_wrong"), verdict("main_wrong")])
    root = tmp_path
    (root / "quest" / ".fi").mkdir(parents=True)
    (root / "quest" / ".fi" / "oracle_review.json").write_text(json.dumps({"equations": {"read_by_other_model": True,
        "verdicts": [{"id": "E1", "standard": True}]}}), encoding="utf-8")
    _root, rec, told = agent_run(tmp_path, fake)
    e = rec["functions"]["decay_rate"]
    assert told == [] and e["status"] == si.UNRESOLVED and "not confirmed against the source" not in e["limitation"]


@pytest.mark.parametrize("other_model, formula", [(False, "k = 1 / x"), (True, "k equals one over x")])
def test_the_worked_example_stays_unconfirmed_without_another_reader_or_fi_s_own_agreement_of_example_and_formula(
        tmp_path, other_model, formula):
    """``standard: true`` from the model that wrote the plan does not count (core/oracle_review.py), and it judges the
    formula, not the example's number: the example counts as confirmed only when FI computed the formula at the example's
    inputs and it agrees (``equation_agrees``)."""
    fake = Fake(write=[fenced(DECAY_MISS), fenced(DECAY_MISS_AGAIN)],
                adjudicate=[verdict("main_wrong"), verdict("main_wrong")])
    (tmp_path / "quest" / ".fi").mkdir(parents=True)
    (tmp_path / "quest" / ".fi" / "oracle_review.json").write_text(json.dumps({"equations": {
        "read_by_other_model": other_model, "verdicts": [{"id": "E1", "standard": True}]}}), encoding="utf-8")
    proto = decay_protocol()
    proto["model"]["equations"][0]["formula"] = formula
    _root, rec, told = agent_run(tmp_path, fake, proto=proto)
    e = rec["functions"]["decay_rate"]
    assert told == [] and e["status"] == si.UNRESOLVED and "not confirmed against the source" in e["limitation"]


def test_the_quality_report_row_keeps_the_unconfirmed_example_qualifier(tmp_path):
    """QUALITY.md's problems table cuts a limitation at 220 characters: the qualifier comes first."""
    from core import quality_report as qr

    fake = Fake(write=[fenced(DECAY_MISS), fenced(DECAY_MISS_AGAIN)],
                adjudicate=[verdict("main_wrong"), verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake)
    rows = [r for r in qr._code_problems(qr._Quest(root)) if "worked example" in json.dumps(r)]
    assert rows and "not confirmed against the source" in json.dumps(rows), rows


def test_a_rewrite_that_agrees_ends_the_check(tmp_path):
    fake = Fake(write=[fenced(DECAY_MISS), fenced(DECAY_RIGHT)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake)
    assert told == [] and rec["functions"]["decay_rate"]["status"] == "agree"


def test_a_first_version_wrong_off_the_example_still_reaches_the_writer_after_the_rewrite(tmp_path):
    """The known positive: the rewrite meets the example and the first version differs from it elsewhere, so the judge is
    asked again and its verdict goes to the code's writer."""
    fake = Fake(write=[fenced(DECAY_MISS), fenced(DECAY_RIGHT)], adjudicate=[verdict("main_wrong"), verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, main=DECAY_MASKED)
    assert fake.count("second_impl") == 2 and fake.count("second_impl.adjudicate") == 2
    assert told == ["decay_rate"]


KNOWN_SIMULATE = "from pkg import model\n\n\ndef run_cell(cell):\n    return {'rate': model.decay_rate(cell['x'])}\n"


def test_a_known_answer_check_that_favours_the_second_version_sends_the_finding_to_the_writer(tmp_path):
    oracle = {"name": "known_rate", "kind": "published_value", "case": {"x": 2.0}, "measure": "rate", "expected": 0.25,
              "tolerance": 0.001}
    fake = Fake(write=[fenced(DECAY_MISS)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, proto=decay_protocol([oracle]), simulate=KNOWN_SIMULATE)
    assert told == ["decay_rate"] and fake.count("second_impl") == 1


def test_a_second_version_that_raises_at_the_example_sends_the_finding_to_the_writer(tmp_path):
    raising = "def decay_rate(x):\n    if x == 2.0:\n        raise ValueError('no rate here')\n    return 1.0 / x ** 2\n"
    fake = Fake(write=[fenced(raising)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake)
    assert told == ["decay_rate"] and fake.count("second_impl") == 1


@pytest.mark.parametrize("record", [{"tested": (), "failed": ("E1",)}, {"failed": ("E1",)}, {"function": "other_name"}])
def test_a_first_version_the_equation_test_did_not_hold_sends_the_finding_to_the_writer(tmp_path, record):
    fake = Fake(write=[fenced(DECAY_MISS)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, record=record)
    assert told == ["decay_rate"] and fake.count("second_impl") == 1


@pytest.mark.parametrize("record", [{"module": "simulate"}, {"located": False}, {"unconfirmed": ("E1",)}])
def test_a_record_that_does_not_hold_this_function_to_the_example_sends_the_finding_to_the_writer(tmp_path, record):
    """The function located in another module, a record of an older FI that names no function, and an equation held
    unconfirmed: the record does not show that this function met its example."""
    fake = Fake(write=[fenced(DECAY_MISS)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, record=record)
    assert told == ["decay_rate"] and fake.count("second_impl") == 1


def test_a_first_version_that_misses_the_example_in_this_comparison_sends_the_finding_to_the_writer(tmp_path):
    """The record says the equation test passed, but this comparison's own first value misses the example: the record is
    about other code, and FI's judge of this comparison decides."""
    main = "# E1\ndef decay_rate(x):\n    return 0.3 / x\n"
    fake = Fake(write=[fenced(DECAY_MISS)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, main=main)
    assert told == ["decay_rate"] and fake.count("second_impl") == 1


def test_a_comparison_whose_first_input_is_not_the_whole_worked_example_sends_the_finding_to_the_writer(tmp_path):
    """The example has an input the function does not take: the comparison's first input is not the example's inputs,
    so its values are not the example's."""
    proto = decay_protocol()
    proto["model"]["equations"][0]["example"]["inputs"] = {"x": 2.0, "y": 3.0}
    fake = Fake(write=[fenced(DECAY_MISS)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, proto=proto)
    assert told == ["decay_rate"] and fake.count("second_impl") == 1


def test_no_equation_test_record_sends_the_finding_to_the_writer(tmp_path):
    fake = Fake(write=[fenced(DECAY_MISS)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, record=False)
    assert told == ["decay_rate"]


def test_a_function_that_returns_several_values_sends_the_finding_to_the_writer(tmp_path):
    main = "# E1\ndef decay_rate(x):\n    return 1.0 / x, x\n"
    ref = "def decay_rate(x):\n    return 1.0 / x ** 2, x\n"
    fake = Fake(write=[fenced(ref)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, main=main)
    assert told == ["decay_rate"] and fake.count("second_impl") == 1


def test_chat_mode_keeps_its_own_repair_and_check_on_the_same_input(tmp_path):
    fake = Fake(write=[fenced(DECAY_MISS)], adjudicate=[verdict("main_wrong")])
    root = make_quest(tmp_path, DECAY_MAIN)
    equation_record(root)
    asked: list[str] = []

    async def repair_main(name, problem, cases):
        asked.append(name)
        return False

    proto = decay_protocol()
    rec = asyncio.run(build(root, fake, [decay_spec()], proto, repair_main=repair_main).run_all())
    e = rec["functions"]["decay_rate"]
    assert asked == ["decay_rate"] and fake.count("second_impl") == 1
    assert e["status"] == si.UNRESOLVED and not e.get("worked_example")


def test_a_step_with_no_worked_example_sends_the_finding_to_the_writer(tmp_path):
    step_proto = {"model": {"summary": "decay", "equations": [{"id": "E1", "formula": "k = 1 / x", "role": "analyses"}],
                            "steps": [{"id": "S1", "name": "decay rate", "does": "k = 1 / x", "inputs": {"x": "s"},
                                       "output": "k in 1/s", "uses": [], "source": "textbook"}]}}
    card = plan_steps.parse(step_proto)[0][0]
    spec = fs.Spec(name="decay_rate", signature="def decay_rate(x=2.0):", purpose="decay rate", equation="S1",
                   kind=fs.STEP, card=card)
    main = "# S1\ndef decay_rate(x=2.0):\n    return 1.0 / x\n"
    ref = "def decay_rate(x=2.0):\n    return 1.0 / x ** 2\n"
    fake = Fake(write=[fenced(ref)], adjudicate=[verdict("main_wrong")])
    root, rec, told = agent_run(tmp_path, fake, main=main, proto=step_proto, spec=spec)
    assert told == ["decay_rate"]


def test_the_comparison_keeps_the_values_at_the_example_inputs_and_clears_them_when_it_cannot_run(tmp_path):
    fake = Fake(write=[fenced(DECAY_RIGHT)])
    root, rec, told = agent_run(tmp_path, fake)
    e = rec["functions"]["decay_rate"]
    assert e["status"] == "agree" and e["at_example"] == {"main": 0.5, "ref": 0.5}
    # the next comparison cannot run: what the earlier one kept is not read as this one's
    (root / si.DIR / "decay_rate.py").write_text("def decay_rate(x:\n", encoding="utf-8")
    (root / "code" / "pkg" / "model.py").write_text(DECAY_MAIN + "\n", encoding="utf-8")
    rec2 = asyncio.run(build(root, Fake(), [decay_spec()], decay_protocol(), repair_by_writer=True).run_all())
    assert "at_example" not in rec2["functions"]["decay_rate"]


def test_an_object_or_a_function_is_not_a_result_to_compare() -> None:
    """The first version returned an object that holds the curve and the second a function that gives it: their types' names
    were compared, and the study said the two versions gave different results. The same name twice is no agreement either."""
    one = [{"x": 1.0}]
    for other in ("function", "Curve"):
        v = si.judge_rows([{"main": {"r": "Curve"}, "ref": {"r": other}}], one, si.REL)
        assert v["status"] == si.UNCONFIRMED and v["compared"] == 0 and not v["disagreements"], other
        assert "an object of type Curve" in v["why"]
    part = {"d": {"y": 2.0, "curve": {"r": "Curve"}}}
    v = si.judge_rows([{"main": part, "ref": part}], one, si.REL)
    assert v["status"] == si.UNCONFIRMED and "curve (an object of type Curve)" in v["why"]
    v = si.judge_rows([{"main": part, "ref": {"d": {"y": 3.0, "curve": {"r": "Curve"}}}}], one, si.REL)
    assert v["status"] == si.DISAGREE, "a number that differs is still found"


# --- a part of the description the calling code does ----------------------------------------------------------------------

FLOOR_PROTO_DOES = "Ea = -R times the slope of ln k against 1/T, and never below 1000 J/mol"
CALLER = """from pkg.model import activation_energy as ea

LOWEST = 1000.0
UNUSED = 7

def run_trial(cell, trial_id, seed):
    value = ea(cell["slope"])
    value = max(value, LOWEST)
    return {"ea": value}
"""
CALLER_LINE = 5  # under the line that names the file: ``value = max(value, LOWEST)``
FLOORED_REF = "def activation_energy(slope):\n    R = 8.314\n    return max(-R * slope, 1000.0)\n"


def _floored(tmp_path, caller=CALLER):
    proto = protocol()
    proto["model"]["steps"][0]["does"] = FLOOR_PROTO_DOES
    proto["model"]["steps"][0]["example"]["inputs"]["slope"] = -50.0
    root = make_quest(tmp_path)
    (root / "code" / "simulate.py").write_text(caller, encoding="utf-8")
    return root, proto


def by_caller(line: object) -> str:
    return json.dumps({"verdict": "done_by_caller", "reason": "the lower limit is applied outside", "line": line})


def test_a_part_the_calling_code_does_is_no_fault_of_the_function(tmp_path):
    """A stored study ended on this: the function's docstring and its caller's next step held the limit the description
    names, and the judge, shown the function alone, called it missing."""
    root, proto = _floored(tmp_path)
    fake = Fake(write=[fenced(FLOORED_REF), fenced(GOOD_REF)], adjudicate=[by_caller(CALLER_LINE)])
    rec = asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_by_writer=True).run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "agree" and rec["calls"] == 3 and "the lower limit is applied outside" in e["why"]
    assert e["done_by_caller"]["line"] == "value = max(value, LOWEST)"
    assert f"[{CALLER_LINE}]     value = max(value, LOWEST)" in fake.prompts[1][1] and "simulate.py, lines" in fake.prompts[1][1]
    rewrite = fake.prompts[2][1]
    assert "returns the value before that part" in rewrite and "max(value" not in rewrite, "no code of the study's"
    # Nothing is asked again while the line stands; when it goes, both are compared again from the description.
    rec = asyncio.run(build(root, Fake(), [spec_for(proto)], proto, repair_by_writer=True).run_all())
    assert rec["functions"]["activation_energy"]["status"] == "agree"
    (root / "code" / "simulate.py").write_text(CALLER.replace("    value = max(value, LOWEST)\n", ""), encoding="utf-8")
    fake = Fake(write=[fenced(FLOORED_REF)], adjudicate=[verdict("main_wrong", "the lower limit is missing")])
    sent = []

    async def told(name, problem, cases):
        sent.append(problem)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_by_writer=True, repair_main=told).run_all())
    assert "the lower limit is missing" in sent[0], "the same function without the caller's line is a fault"


@pytest.mark.parametrize("line", [99, 0, None, "", "value = max(value, LOWEST)", 1, 4])
def test_a_line_that_is_not_one_of_the_calling_code_settles_nothing(tmp_path, line):
    root, proto = _floored(tmp_path, CALLER.replace("    value = max(value, LOWEST)", "    # the floor is applied by the caller"))
    fake = Fake(write=[fenced(FLOORED_REF)], adjudicate=[by_caller(line)])
    rec = asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_by_writer=True).run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and e["adjudication"]["verdict"] == "card_ambiguous" and "done_by_caller" not in e


@pytest.mark.parametrize("change", [("LOWEST = 1000.0", "LOWEST = 0.0"),
                                    ("    return {", "    other = ea(cell['slope'])\n    return {")])
def test_the_calling_code_changed_anywhere_near_a_use_is_read_again(tmp_path, change):
    """The line that applies the limit still stands, but the limit's value or a new use makes what was read there untrue."""
    root, proto = _floored(tmp_path)
    fake = Fake(write=[fenced(FLOORED_REF), fenced(GOOD_REF)], adjudicate=[by_caller(CALLER_LINE)])
    asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_by_writer=True).run_all())
    (root / "code" / "simulate.py").write_text("# moved down a line\n" + CALLER, encoding="utf-8")
    asyncio.run(build(root, Fake(), [spec_for(proto)], proto, repair_by_writer=True).run_all())
    (root / "code" / "simulate.py").write_text(CALLER.replace(*change), encoding="utf-8")
    fake = Fake(write=[fenced(FLOORED_REF)], adjudicate=[verdict("main_wrong", "the limit is not applied")])
    rec = asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_by_writer=True,
                            writer_can_repair=lambda _n: False).run_all())
    e = rec["functions"]["activation_energy"]
    assert e["found_wrong"] is True and "done_by_caller" not in e


def test_a_part_done_by_the_caller_is_not_accepted_when_a_use_was_not_shown():
    reply = by_caller(2)
    assert si.parse_verdict(reply, "# a.py\nx = max(f(1), 2)")[0] == "done_by_caller"
    assert si.parse_verdict(reply, f"# a.py\nx = max(f(1), 2)\n\n# (1 {si.NOT_SHOWN})")[0] == "card_ambiguous"


def test_the_calling_code_shown_is_every_use_outside_the_function_and_no_test(tmp_path):
    root, _proto = _floored(tmp_path)
    (root / "code" / "pkg" / "tests").mkdir()
    (root / "code" / "pkg" / "tests" / "test_model.py").write_text("activation_energy(1)\n", encoding="utf-8")
    (root / "code" / "test_x.py").write_text("activation_energy(2)\n", encoding="utf-8")
    (root / "code" / "experiment.py").write_text("import pkg.model as m\nrows = list(map(m.activation_energy, [3.0]))\n", encoding="utf-8")
    shown = si.callers_text(root, "activation_energy")
    assert "LOWEST = 1000.0" in shown and "UNUSED" not in shown
    assert "ea(cell" in shown and "map(m.activation_energy" in shown and "def activation_energy" not in shown
    assert "activation_energy(1)" not in shown and "activation_energy(2)" not in shown
    assert si.callers_text(root, "nothing_uses_it") == ""
    (root / "code" / "experiment.py").write_text("".join(
        f"def f{i}():\n    return m.activation_energy({i})\n" + "#\n" * 40 for i in range(12)), encoding="utf-8")
    assert "more place(s) that use it are not shown" in si.callers_text(root, "activation_energy")


def test_a_function_found_wrong_with_no_round_left_to_repair_it_is_written_down(tmp_path):
    root = make_quest(tmp_path, MUTANT_MAIN)
    proto = protocol()
    fake = Fake(write=[fenced(GOOD_REF)], adjudicate=[verdict("main_wrong", "the sign of the slope is lost")])
    rec = asyncio.run(build(root, fake, [spec_for(proto)], proto, repair_by_writer=True,
                            writer_can_repair=lambda name: name != "activation_energy").run_all())
    e = rec["functions"]["activation_energy"]
    assert e["status"] == "unresolved" and e["found_wrong"] is True
    assert "the study's own version is the wrong one: the sign of the slope is lost." in e["limitation"]
    from core import paper_facts

    assert "says the study's own version is the wrong one" in paper_facts.second_version_text(root, "activation_energy")
