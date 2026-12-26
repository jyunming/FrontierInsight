"""A small test per equation of the plan's model, written by FI from the plan's own worked example
(core/equation_tests.py). Neutral models only: a cooling cup, a damped spring."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from core import equation_tests as eqt
from tests.equation_judge_helpers import fi_verdict

# A damped spring: the quality factor Q = sqrt(m k) / c. The wrong version divides by a different quantity.
SPRING = {"summary": "a mass on a damped spring", "equations": [
    {"id": "E1", "formula": "Q = sqrt(m * k) / c", "role": "generates", "source": "derivation",
     "derivation": "the ratio of stored to lost energy per radian",
     "example": {"inputs": {"m": 2.0, "k": 8.0, "c": 0.5}, "expected_formula": "sqrt(m * k) / c"}},
    {"id": "E2", "formula": "T = 2 * pi / sqrt(k / m)", "role": "analyses", "source": "derivation",
     "example": {"untestable": "the period is read from a simulated trace, not computed in closed form"}},
    {"id": "E3", "formula": "x(t) = x0 * exp(-g * t)", "role": "generates", "source": "derivation"},
    {"id": "E4", "formula": "loss = c * v", "role": "narrates", "source": "derivation"},
]}
PROTOCOL = {"model": SPRING}


def _row(rows: list[dict[str, Any]], eid: str) -> dict[str, Any]:
    return next(r for r in rows if r["id"] == eid)


def test_a_worked_example_is_computed_by_fi_and_what_is_missing_or_unusable_is_named() -> None:
    rows = eqt.example_rows(PROTOCOL)
    assert [r["id"] for r in rows] == ["E1", "E2", "E3"], "an equation with another role gets no example"
    ok = _row(rows, "E1")
    assert ok["state"] == "ok" and ok["expected"] == pytest.approx(8.0) and ok["inputs"] == {"m": 2.0, "k": 8.0, "c": 0.5}
    assert _row(rows, "E2")["state"] == "untestable" and "simulated trace" in _row(rows, "E2")["why"]
    assert _row(rows, "E3")["state"] == "missing"
    bad = {"model": {"equations": [
        {"id": "E1", "formula": "y = a * b", "role": "generates",
         "example": {"inputs": {"a": 2.0}, "expected_formula": "a * b"}},  # b is not an input
        {"id": "E2", "formula": "y = a", "role": "generates", "example": {"inputs": {"a": "two"}, "expected_formula": "a"}},
        {"id": "E3", "formula": "y = a", "role": "generates", "example": "see the paper"},
    ]}}
    rows = eqt.example_rows(bad)
    assert [r["state"] for r in rows] == ["unusable"] * 3
    assert "uses b, which are not among its `inputs`" in rows[0]["why"]
    text = eqt.request([r for r in rows if r["state"] != "ok"])
    assert "relative 1e-6" in text and "E1" in text and "Change only these equations' `example`" in text
    assert eqt.request(eqt.example_rows({"model": {"equations": SPRING["equations"][:1]}})) == ""


def test_the_tolerance_is_a_rule_a_closed_form_is_relative_1e_6_and_a_method_brings_its_own() -> None:
    def row(example: dict[str, Any]) -> dict[str, Any]:
        base = {"inputs": {"a": 2.0}, "expected_formula": "a ** 2"}
        return eqt.example_rows({"model": {"equations": [
            {"id": "E1", "formula": "y = a^2", "role": "generates", "example": {**base, **example}}]}})[0]

    closed = row({})
    assert closed["rel"] == eqt.RELATIVE == 1e-6 and closed["abs"] == 0.0, "a non-zero output has no absolute floor"
    assert row({"tolerance": 1e-3})["rel"] == 1e-6, "a stated tolerance without a method never loosens the test"
    assert row({"tolerance": 1e-9})["rel"] == 1e-9, "but it may tighten it"
    stepped = row({"method": "explicit Euler, dt = 0.01", "tolerance": 5e-3, "tolerance_mode": "relative"})
    assert stepped["state"] == "ok" and stepped["rel"] == 5e-3 and stepped["method"].startswith("explicit Euler")
    absolute = row({"method": "bisection", "tolerance": 1e-4, "tolerance_mode": "absolute"})
    assert absolute["rel"] == 0.0 and absolute["abs"] == 1e-4
    no_tol = row({"method": "explicit Euler, dt = 0.01"})
    assert no_tol["state"] == "unusable" and "no tolerance of its own" in no_tol["why"], "the method's setting is never guessed"


def _beside(example: dict[str, Any], **on_equation: Any) -> dict[str, Any]:
    """A protocol whose one equation states ``on_equation`` (method, tolerance) beside its example, not inside it."""
    return {"model": {"equations": [{"id": "E1", "formula": "y = a^2 with a correction found by a root search",
                                     "role": "analyses", "example": example, **on_equation}]}}


def test_a_method_and_tolerance_the_plan_wrote_beside_the_example_are_the_examples() -> None:
    """A real plan wrote `method`, `tolerance` and `tolerance_mode` on the equation, next to `example`: the test read only
    the example, held a numerical method's output to round-off, and code that met the example well within the plan's
    tolerance was sent back to the coding agent for it."""
    example = {"inputs": {"a": 2.0}, "expected_formula": "a ** 2"}
    row = eqt.example_rows(_beside(example, method="root search on a bracket", tolerance=0.001,
                                   tolerance_mode="relative"))[0]
    assert row["state"] == "ok" and row["rel"] == 0.001 and row["method"] == "root search on a bracket"
    assert eqt.stated_example(_beside(example)["model"]["equations"][0]) == example, "nothing stated beside: as written"
    # a tolerance the example states itself is never replaced by the equation's
    own = {**example, "method": "Newton", "tolerance": 1e-8, "tolerance_mode": "relative"}
    assert eqt.example_rows(_beside(own, method="root search", tolerance=0.001, tolerance_mode="relative"))[0]["rel"] == 1e-8
    # beside the example as inside it: a method with no tolerance is still the plan's to give, never guessed
    assert eqt.example_rows(_beside(example, method="root search"))[0]["state"] == "unusable"
    # and a tolerance without a method only tightens the test
    assert eqt.example_rows(_beside(example, tolerance=0.001))[0]["rel"] == eqt.RELATIVE


def test_the_tolerance_keys_are_taken_one_by_one_from_the_example_then_the_equation() -> None:
    """The method beside the example and the tolerance inside it (or the reverse) are both the plan's: each key the
    example lacks comes from the equation."""
    base = {"inputs": {"a": 2.0}, "expected_formula": "a ** 2"}
    row = eqt.example_rows(_beside({**base, "tolerance": 0.05}, method="midpoint", tolerance_mode="absolute"))[0]
    assert row["state"] == "ok" and row["method"] == "midpoint" and row["rel"] == 0.0 and row["abs"] == 0.05
    row = eqt.example_rows(_beside({**base, "method": "midpoint", "tolerance_mode": "absolute"}, tolerance=0.05))[0]
    assert row["state"] == "ok" and row["method"] == "midpoint" and row["abs"] == 0.05
    # the example's own key still wins over the equation's
    row = eqt.example_rows(_beside({**base, "tolerance": 0.05}, method="midpoint", tolerance=0.5,
                                   tolerance_mode="absolute"))[0]
    assert row["abs"] == 0.05


def test_the_plans_tolerance_beside_the_example_passes_a_near_value_and_still_fails_a_wrong_one(tmp_path: Path) -> None:
    """Run through FI's own test file: 1e-4 off passes the plan's 0.1%, 0.3% off (the known positive) still fails."""
    protocol = _beside({"inputs": {"a": 2.0}, "expected_formula": "a ** 2"}, method="root search", tolerance=0.001,
                       tolerance_mode="relative")
    code = tmp_path / "code"
    results = {}
    for name, factor in (("near", 1.0001), ("wrong", 1.003)):
        if code.exists():
            shutil.rmtree(code)
        _write_package(code, f"# E1\ndef square(a):\n    return {factor} * a ** 2\n")
        located = eqt.locate(protocol, {"spring/model.py": (code / "spring" / "model.py").read_text(encoding="utf-8")})
        case_list = eqt.cases(eqt.example_rows(protocol), located)
        eqt.write(code, case_list)
        eqt.write_values(code, case_list)
        results[name] = _run(code)[0][0]["status"]
    assert results == {"near": "ok", "wrong": "mismatch"}


def _write_package(code: Path, model_source: str) -> None:
    (code / "spring").mkdir(parents=True)
    (code / "spring" / "__init__.py").write_text("from . import model\n", encoding="utf-8")
    (code / "spring" / "model.py").write_text(model_source, encoding="utf-8")


CORRECT = "import math\n\n\n# E1\ndef quality(m, k, c):\n    return math.sqrt(m * k) / c\n"
WRONG = "import math\n\n\n# E1\ndef quality(m, k, c):\n    return math.sqrt(m / k) / c\n"  # a different normalisation
RENAMED = "import math\n\n\n# E1\ndef quality(mass, k, c):\n    return math.sqrt(mass * k) / c\n"


def _run(code: Path) -> tuple[list[dict[str, Any]], str]:
    shutil.rmtree(code / "spring" / "__pycache__", ignore_errors=True)  # the same size, rewritten in the same second
    done = subprocess.run([sys.executable, "-B", eqt.TEST_PATH, "--json"], cwd=code, capture_output=True, text=True, timeout=60)
    return eqt.parse_results(done.stdout) or [], done.stdout + done.stderr


def _cases(code: Path) -> list[dict[str, Any]]:
    sources = {"spring/model.py": (code / "spring" / "model.py").read_text(encoding="utf-8")}
    located = eqt.locate(PROTOCOL, sources)
    assert {k: located["E1"][k] for k in ("module", "function", "file")} == {
        "module": "spring.model", "function": "quality", "file": "spring/model.py"}
    assert [p["name"] for p in located["E1"]["static"]["params"]] == ["m", "k", "c"], "FI's own reading of it"
    assert located["E2"] is None and located["E3"] is None
    return eqt.cases(eqt.example_rows(PROTOCOL), located)


def test_an_equation_implemented_wrongly_is_caught_and_a_correct_one_passes(tmp_path: Path) -> None:
    code = tmp_path / "code"
    _write_package(code, CORRECT)
    eqt.write(code, _cases(code))
    eqt.write_values(code, _cases(code))   # a person's copy, delivered at the end of a quest
    results, _out = _run(code)
    assert [(r["id"], r["status"]) for r in results] == [("E1", "ok")]
    (code / "spring" / "model.py").write_text(WRONG, encoding="utf-8")
    results, out = _run(code)
    assert [(r["id"], r["status"]) for r in results] == [("E1", "mismatch")]
    assert "8.0" not in out and "0.5" not in out and "expected" not in out.lower().replace("expected_formula", ""), (
        "the runner's output names no number of the worked example")
    (code / "spring" / "model.py").write_text(RENAMED, encoding="utf-8")
    results, _out = _run(code)
    assert results[0]["status"] == "contract" and "m" in results[0]["detail"].split("take ")[1]
    (code / "spring" / "model.py").write_text("def quality(m, k, c):\n    # E1\n    raise ValueError('nope')\n", encoding="utf-8")
    assert _run(code)[0][0]["status"] == "error"


def test_the_generated_file_is_also_a_pytest_file_and_is_fi_s_not_the_model_s(tmp_path: Path) -> None:
    code = tmp_path / "code"
    _write_package(code, WRONG)
    path = eqt.write(code, _cases(code))
    eqt.write_values(code, _cases(code))
    text = path.read_text(encoding="utf-8")
    assert "Written by Frontier Insight (never by the model" in text and "def test_e1():" in text
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)], cwd=code,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "mismatch" in done.stdout, done.stdout[-800:]
    assert eqt.write(code, []) is None and not path.exists(), "no case: no file"


def test_a_failure_is_reported_by_its_function_and_equation_never_by_a_number() -> None:
    result = {"id": "E1", "function": "quality", "status": "mismatch", "detail": ""}
    text = eqt.failure_message(result, "Q = sqrt(m * k) / c")
    assert "`quality`" in text and "equation E1" in text and "Q = sqrt(m * k) / c" in text
    assert "8.0" not in text and "2.0" not in text
    contract = eqt.failure_message({**result, "status": "contract", "detail": "the function must take c as arguments, named so"}, "f")
    assert "must take c" in contract


def test_what_cannot_be_tested_is_said_plainly() -> None:
    rows = eqt.example_rows(PROTOCOL)
    notes = eqt.untested_notes(rows, {"E1": None})
    assert any("E1" in n and "no function of the code that can be imported" in n for n in notes)
    assert any("E2" in n and "no closed form" in n for n in notes)
    assert any("E3" in n and "no worked example" in n for n in notes)


def test_a_function_in_the_scenario_script_is_found_and_a_method_is_not() -> None:
    sources = {"simulate.py": "# E1\ndef quality(m, k, c):\n    return 1\n\n\nclass A:\n    # E3\n    def f(self):\n        pass\n"}
    found = eqt.locate(PROTOCOL, sources)
    assert found["E1"]["module"] == "simulate" and found["E3"] is None
    assert eqt.module_of("pkg/model.py") == "pkg.model" and eqt.module_of("pkg/__init__.py") == "pkg"


def test_the_design_prompt_and_the_outline_prompt_state_the_contract() -> None:
    from core import engine

    assert "worked example" in engine._PLAN_DIRECTIVE and '"example": {"inputs"' in engine._PLAN_DIRECTIVE
    outline = (Path(__file__).resolve().parents[1] / "agents" / "implement_outline.md").read_text(encoding="utf-8")
    assert "`implements`" in outline and "`depends_on`" in outline and "example.inputs" in outline
    json.dumps(eqt.EXAMPLE_RULE)


def test_a_tiny_output_is_held_to_its_size_and_only_an_exact_zero_gets_the_round_off_floor(tmp_path: Path) -> None:
    def case(formula: str, inputs: dict[str, float]) -> dict[str, Any]:
        rows = eqt.example_rows({"model": {"equations": [{"id": "E1", "formula": "y = f(x)", "role": "generates",
                                                          "example": {"inputs": inputs, "expected_formula": formula}}]}})
        return eqt.cases(rows, {"E1": {"module": "m", "function": "f", "file": "m.py"}})[0]

    tiny = case("exp(-x)", {"x": 40.0})
    zero = case("x - x", {"x": 3.0})
    assert tiny["abs"] == 0.0 and zero["abs"] == eqt.ABSOLUTE_FLOOR
    (tmp_path / "m.py").write_text("def f(x):" + chr(10) + "    return 0.0" + chr(10), encoding="utf-8")
    for name, c, want in (("tiny", tiny, "mismatch"), ("zero", zero, "ok")):
        one = [{**c, "module": "m", "function": "f"}]
        assert fi_verdict(one, tmp_path)[0]["status"] == want, name


# --- `untestable` is accepted only when something else checks the equation -----------------------------------------------

BARE = {"model": {"equations": [
    {"id": "E1", "formula": "y = f(x)", "role": "generates", "source": "derivation",
     "example": {"untestable": "no closed form for its output"}},
    {"id": "E2", "formula": "z = g(y)", "role": "analyses", "source": "derivation",
     "example": {"untestable": "read from a trace"}}]}}


def test_an_untestable_generating_equation_with_no_other_check_is_unprotected_and_the_plan_is_asked_for_one() -> None:
    rows = eqt.example_rows(BARE)
    assert _row(rows, "E1")["state"] == "unprotected" and _row(rows, "E2")["state"] == "untestable"
    text = eqt.request([r for r in rows if r["state"] in ("missing", "unusable", "unprotected")])
    assert "E1" in text and "nothing else checks it" in text and "`symmetry`" in text and "E2" not in text
    notes = eqt.untested_notes(rows, {})
    assert any("equation E1 is not tested at all" in n for n in notes)
    assert eqt.untested_core(BARE) == ["E1"]
    assert "E1 that generates the study's data is not tested at all" in eqt.write_note(BARE)


@pytest.mark.parametrize("kind", ["special_case", "invariant", "symmetry", "second_implementation", "conservation"])
def test_a_check_of_the_right_kind_that_names_the_equation_makes_untestable_acceptable(kind: str) -> None:
    covered = {**BARE, "oracles": [{"name": "limit_check", "kind": kind, "check": "behaviour of E1 at the limit",
                                    "expected": 0.0, "reference": "derivation: the limit"}]}
    row = _row(eqt.example_rows(covered), "E1")
    assert row["state"] == "untestable" and row["covered_by"] == "limit_check"
    assert eqt.untested_core(covered) == [] and eqt.write_note(covered) == ""
    assert "tests it instead" in " ".join(eqt.untested_notes(eqt.example_rows(covered), {}))


def test_a_check_that_names_another_equation_or_is_another_kind_does_not_count() -> None:
    other = {**BARE, "oracles": [{"name": "elsewhere", "kind": "special_case", "check": "E2 at a limit", "expected": 1.0,
                                  "reference": "derivation: by hand"},
                                 {"name": "converges", "kind": "convergence_rate", "check": "E1 converges", "expected": 2.0,
                                  "reference": "derivation: order"}]}
    assert _row(eqt.example_rows(other), "E1")["state"] == "unprotected"


# --- the equation as written, computed on its own example's inputs ------------------------------------------------------
# In the suite's rounds, 35 of 90 worked examples could be checked against their own equation this way, and none
# disagreed: the check is insurance before the run, and after a failure it tells the code's fault from the example's.

ARRHENIUS = "k = A * exp(-Ea / (R * T))"  # suite r1 kinetics, verbatim
ARRHENIUS_INPUTS = {"A": 1e10, "Ea": 50000.0, "R": 8.314, "T": 300.0}


@pytest.mark.parametrize(("formula", "inputs", "value"), [
    (ARRHENIUS, ARRHENIUS_INPUTS, 19.67488661945756),
    ("k(T) = A * exp(-Ea / (R * T))", ARRHENIUS_INPUTS, 19.67488661945756),
    ("N_abs = Phi * A * (1 - exp(-alpha * t))", {"Phi": 68.0, "A": 1.0, "alpha": 0.005, "t": 35.0}, 10.9169225876939),
])
def test_an_equation_that_defines_one_name_is_computed_on_the_examples_inputs(formula, inputs, value) -> None:  # noqa: ANN001
    assert abs(eqt.equation_value(formula, inputs) - value) < 1e-9 * value


@pytest.mark.parametrize("formula", [
    "Bonferroni rejects i when p_i <= q/m",                      # a relation
    "p_i <= q / m",
    "z_i = mu_i + epsilon_i, epsilon_i ~ N(0,1)",                # a distribution
    "Ea_hat = -R * b; lnA_hat = a - b * xbar",                    # several definitions
    "y = log(x)",                                                 # log of which base
    "y = sin(x)",                                                 # an angle with no unit
    "y = gamma(x)",                                               # in prose, maybe the author's own gamma
    "y = c0 * exp(-k * t)",                                       # a name the inputs do not give
])
def test_an_equation_fi_cannot_read_for_sure_is_not_judged(formula: str) -> None:
    assert eqt.equation_value(formula, {"x": 1.0, "q": 0.05, "m": 20.0, "R": 8.3, "b": 1.0, "a": 1.0, "xbar": 0.1,
                                        "c0": 1.0, "k": 1.0}) is None


def _one(formula: str, example: dict[str, Any]) -> dict[str, Any]:
    return eqt.example_rows({"model": {"equations": [{"id": "E1", "formula": formula, "role": "generates",
                                                      "example": example}]}})[0]


def test_an_example_its_own_equation_gives_is_recorded_as_agreeing() -> None:
    row = _one(ARRHENIUS, {"inputs": ARRHENIUS_INPUTS, "expected_formula": "A * exp(-Ea / (R * T))"})
    assert row["state"] == "ok" and row["equation_agrees"] is True
    assert "equation_agrees" not in _one("y = c0 * exp(-k * t)", {"inputs": {"k": 1.0, "t": 1.0},
                                                                   "expected_formula": "exp(-k * t)"})


def test_an_example_that_contradicts_its_own_equation_is_not_used_and_goes_to_the_one_request() -> None:
    # No real plan did this yet; a wrong unit factor is the likely way (J against kJ).
    row = _one(ARRHENIUS, {"inputs": ARRHENIUS_INPUTS, "expected_formula": "A * exp(-Ea / (1000 * R * T))"})
    assert row["state"] == "unusable" and row["equation_agrees"] is False
    assert "19.67488662" in row["why"] and "the equation as written gives" in row["why"]
    asked = eqt.request([row])
    assert "E1" in asked and "the equation as written gives" in asked
    # Within the test's own tolerance it agrees: correct code would pass it.
    near = _one(ARRHENIUS, {"inputs": ARRHENIUS_INPUTS, "expected_formula": "A * exp(-Ea / (R * T)) * (1 + 1e-7)"})
    assert near["state"] == "ok" and near["equation_agrees"] is True


def test_a_left_side_argument_the_right_side_does_not_use_is_not_read() -> None:
    inputs = {**ARRHENIUS_INPUTS, "T_amb": 298.0}
    assert eqt.equation_value("k(T) = A * exp(-Ea / (R * T_amb))", inputs) is None


def test_an_output_near_zero_that_differs_only_by_round_off_is_not_called_contradicting() -> None:
    # Held to its size the test would fail; beyond round-off it does not differ: FI does not judge.
    row = _one("y = a - b", {"inputs": {"a": 1.0, "b": 1.0 - 1e-15}, "expected_formula": "1e-15"})
    assert row["state"] == "ok" and "equation_agrees" not in row


def test_a_value_beside_inputs_for_a_name_of_the_formula_makes_the_example_unusable() -> None:
    row = _one("y = a * b + c", {"inputs": {"a": 2.0}, "b": 3.0, "c": 1.0, "expected_formula": "a * 3 + 1"})
    assert row["state"] == "unusable" and "it gives b, c beside `inputs`; put every value the equation needs in `inputs`" in row["why"]


def test_a_note_key_that_is_not_a_name_of_the_formula_leaves_the_example_usable() -> None:
    row = _one("y = a * b", {"inputs": {"a": 2.0, "b": 3.0}, "expected_value": 6.0, "expected_formula": "a * b"})
    assert row["state"] == "ok" and row["expected"] == 6.0


def test_a_key_that_is_the_equations_own_output_or_a_function_leaves_the_example_usable() -> None:
    row = _one("y = sqrt(a * b)", {"inputs": {"a": 2.0, "b": 8.0}, "y": 4.0, "sqrt": 1, "expected_formula": "4"})
    assert row["state"] == "ok"
