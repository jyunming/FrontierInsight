"""The study contract (core/contract.py): a plan's design read into typed parts by fixed rules, with what could not be
placed named in ``gaps`` instead of guessed."""

from __future__ import annotations

import pytest

from core import contract as C


def _old_plan() -> dict:
    """An older plan: results with no role, a precision target written as a sentence starting with an id, figures
    given only by file name, bounds on a result and on another path."""
    return {
        "hypothesis": "the ratio grows with the load",
        "method": "run each setting many times",
        "figures_planned": ["figures/ratio.png", "figures/spread.png"],
        "result_assertions": [{"path": "ratio", "min": 0, "max": 1, "reason": "a share"},
                              {"path": "other.value", "min": 0, "max": 10}],
        "protocol": {
            "grid": {"load": [1, 2, 4], "method": ["plain", "careful"]},
            "in_each_run": {"variant": ["a", "b"]},
            "constants": {"base_seed": 7, "width": 3.0}, "thresholds": {"limit": 0.5},
            "runs_per_setting": 20, "seed_policy": "one seed per trial",
            "metrics": [{"id": "ratio", "kind": "proportion", "estimand": "share of hits", "unit": "a trial"},
                        {"id": "spread", "kind": "mean", "estimand": "spread", "unit": "a trial", "label": "Spread"}],
            "precision": {"target_half_width": 0.05, "metric": "ratio (at the middle load)", "reason": "enough"},
            "labels": {"ratio": "Hit share"},
            "grid_note": "loads chosen to span the range",
            "steps": [{"id": "S1", "name": "draw"}],
        },
    }


def test_an_older_plan_is_read_by_rule_and_what_it_lacks_is_named() -> None:
    c = C.from_design(_old_plan())
    assert [r.id for r in c.results] == ["ratio", "spread"]
    assert {r.role for r in c.results} == {"result"}
    ratio = c.result("ratio")
    assert ratio is not None and ratio.kind == "proportion" and ratio.observation == "a trial"
    assert ratio.label == "Hit share" and ratio.range == C.Range(min=0, max=1, reason="a share")
    assert c.checks.assertions == ({"path": "other.value", "min": 0, "max": 10},)
    assert c.settings.compared == {"load": (1, 2, 4), "method": ("plain", "careful")}
    assert c.settings.in_each_run == {"variant": ("a", "b")}
    assert c.settings.fixed == {"base_seed": 7, "width": 3.0, "limit": 0.5}
    assert c.budget.runs_per_setting == 20
    assert c.budget.precision == C.Precision(target="ratio", half_width=0.05, reason="enough")
    assert [f.declared for f in c.figures] == [False, False] and c.figures[0].file == "figures/ratio.png"
    assert c.model["steps"] == [{"id": "S1", "name": "draw"}]
    assert c.notes["seed_policy"] == "one seed per trial" and c.notes["grid_note"].startswith("loads")
    assert any("no role" in g for g in c.gaps)
    assert any("2 figure(s) only by file name" in g for g in c.gaps)
    assert not any("kept only as notes" in g for g in c.gaps)  # a *_note key and steps are placed, not a gap


def test_a_precision_target_that_names_no_declared_result_is_left_out_and_said() -> None:
    plan = _old_plan()
    plan["protocol"]["precision"]["metric"] = "the hit share at the middle load"
    c = C.from_design(plan)
    assert c.budget.precision is None and c.budget.runs_per_setting == 20
    assert any("no precision target" in g for g in c.gaps)
    plan["protocol"]["precision"]["metric"] = "ratios"  # starts with an id but goes on with letters: not that id
    assert C.from_design(plan).budget.precision is None


def test_a_plan_in_the_contract_form_is_read_with_its_roles_comparisons_derived_and_figures() -> None:
    plan = _old_plan()
    p = plan["protocol"]
    p["metrics"][0].update(role="physical_bound", depends_on=["load"])
    p["metrics"][1]["role"] = "result"
    p["metrics"].append({"id": "wall_s", "kind": "mean", "role": "timing", "estimand": "time of the solve"})
    p["comparisons"] = [{"id": "ratio_gain", "result": "ratio", "across": "method", "values": ["plain", "careful"]}]
    p["derived"] = [{"id": "covered", "inputs": ["spread"], "kind": "proportion"}]
    p["figures"] = [{"file": "figures/ratio.png", "shows": ["ratio", "ratio_gain"], "x": "load", "series": "method"}]
    c = C.from_design(plan)
    assert c.role_of("ratio") == "physical_bound" and c.role_of("wall_s") == "timing"
    assert c.role_of("anything_else") == "diagnostic"
    assert c.result("ratio").depends_on == ("load",)
    assert c.comparisons[0].how == "difference" and c.derived[0].formula is None
    assert c.figures == (C.Figure(id="fig1", file="ratio.png", shows=("ratio", "ratio_gain"), x="load",
                                  series="method"),)
    assert not any("no role" in g or "file name" in g for g in c.gaps)


def test_a_part_that_refers_to_something_undeclared_is_left_out_and_the_rest_kept() -> None:
    plan = _old_plan()
    p = plan["protocol"]
    p["comparisons"] = [{"id": "good", "result": "ratio", "across": "load"},
                        {"id": "bad", "result": "missing_result", "across": "load"}]
    p["figures"] = [{"file": "a.png", "shows": ["ratio"], "x": "load"},
                    {"file": "b.png", "shows": ["ratio"], "x": "not_a_setting"}]
    p["metrics"][1]["depends_on"] = ["load", "nowhere"]
    c = C.from_design(plan)
    assert [x.id for x in c.comparisons] == ["good"]
    assert [f.file for f in c.figures] == ["a.png"]
    assert c.result("spread").depends_on == ("load",)
    assert any("comparison `bad`" in g for g in c.gaps) and any("figure `fig2`" in g for g in c.gaps)
    assert any("nowhere" in g for g in c.gaps)


def test_the_contract_refuses_what_cannot_hold() -> None:
    with pytest.raises(ValueError, match="more than once"):
        C.StudyContract(results=(C.Result(id="x"), C.Result(id="x")))
    with pytest.raises(ValueError, match="above its max"):
        C.Range(min=2, max=1)
    with pytest.raises(ValueError):
        C.Figure(id="f", file="f.png", panels=C.MAX_PANELS + 1)
    with pytest.raises(ValueError, match="precision target"):
        C.StudyContract(results=(C.Result(id="x"),),
                        budget=C.Budget(precision=C.Precision(target="y", half_width=0.1)))
    with pytest.raises(ValueError):
        C.Result(id="x", role="headline")


@pytest.mark.parametrize("design", [None, {}, {"protocol": "not a mapping"},
                                    {"protocol": {"metrics": ["junk", {"id": "x", "kind": "count"}], "grid": [1, 2],
                                                  "precision": {"metric": 3}, "runs_per_setting": 0}}])
def test_a_plan_of_any_shape_gives_a_contract_and_never_raises(design) -> None:
    c = C.from_design(design)
    assert isinstance(c, C.StudyContract)
    if design and isinstance(design.get("protocol"), dict) and design["protocol"].get("metrics"):
        assert any("result `x`" in g for g in c.gaps) and any("run budget" in g for g in c.gaps)


def test_ids_that_are_not_names_and_ids_given_twice_are_left_out_and_said() -> None:
    c = C.from_design({"protocol": {"metrics": [{"id": "x"}, {"id": "x"}, {"id": None}, {"id": 7}]}})
    assert [r.id for r in c.results] == ["x"]
    assert any("more than once" in g for g in c.gaps)
    assert sum("which is not a name" in g for g in c.gaps) == 2


def test_a_derived_quantity_that_uses_one_listed_after_it_is_kept_when_another_part_is_broken() -> None:
    c = C.from_design({"protocol": {
        "grid": {"load": [1, 2]}, "metrics": [{"id": "x", "role": "result"}],
        "derived": [{"id": "a", "inputs": ["b"]}, {"id": "b", "inputs": ["x"]}, {"id": "c", "inputs": ["nowhere"]}],
        "comparisons": [{"id": "bad", "result": "nowhere", "across": "load"}]}})
    assert sorted(d.id for d in c.derived) == ["a", "b"] and c.comparisons == ()
    assert any("derived `c`" in g for g in c.gaps) and any("comparison `bad`" in g for g in c.gaps)


def test_a_part_that_is_not_a_table_or_a_list_is_said_not_silently_dropped() -> None:
    c = C.from_design({"protocol": {"metrics": ["junk", {"id": "x"}], "grid": [1, 2], "oracles": "check it"}})
    assert [r.id for r in c.results] == ["x"]
    assert any("1 entry of the metrics" in g for g in c.gaps)
    assert any("the grid is not a table" in g for g in c.gaps)
    assert any("the known-answer checks is not a list" in g for g in c.gaps)


def test_a_result_with_no_role_among_ones_with_a_role_is_named() -> None:
    c = C.from_design({"protocol": {"metrics": [{"id": "curve", "role": "reference"}, {"id": "value"}]}})
    assert c.role_of("curve") == "reference" and c.role_of("value") == "result"
    assert any("no role for `value`" in g for g in c.gaps)


def test_a_constant_is_not_a_setting_a_result_depends_on_or_a_figure_is_drawn_along() -> None:
    settings = C.Settings(compared={"load": (1, 2)}, fixed={"limit": 0.5})
    with pytest.raises(ValueError, match="not varied settings"):
        C.StudyContract(settings=settings, results=(C.Result(id="x", depends_on=("limit",)),))
    with pytest.raises(ValueError, match="not a varied setting"):
        C.StudyContract(settings=settings, results=(C.Result(id="x"),),
                        figures=(C.Figure(id="f", file="f.png", shows=("x",), x="limit"),))
    c = C.from_design({"protocol": {"grid": {"load": [1, 2]}, "constants": {"limit": 0.5},
                                    "metrics": [{"id": "x", "role": "result", "depends_on": ["load", "limit"]}]}})
    assert c.result("x").depends_on == ("load",) and any("limit" in g for g in c.gaps)


def test_a_condition_a_proportion_is_given_must_be_declared() -> None:
    with pytest.raises(ValueError, match="is given"):
        C.StudyContract(results=(C.Result(id="rate", kind="proportion", given="event"),))
    c = C.from_design({"protocol": {"metrics": [{"id": "rate", "role": "result", "given": "event"}]}})
    assert c.result("rate").given is None and any("is given `event`" in g for g in c.gaps)


def test_a_copy_with_changes_is_checked_again() -> None:
    c = C.StudyContract(settings=C.Settings(compared={"load": (1, 2)}), results=(C.Result(id="x"),))
    with pytest.raises(ValueError, match="not a declared result"):
        c.model_copy(update={"comparisons": (C.Comparison(id="d", result="missing", across="load"),)})
    assert c.model_copy(update={"labels": {"x": "X"}}).labels == {"x": "X"}


def test_the_last_review_round_figures_not_a_list_an_empty_role_a_condition_on_a_derived_and_equal_entries() -> None:
    c = C.from_design({"protocol": {"metrics": [{"id": "x", "role": "result"}], "figures": {"id": "f"}}})
    assert c.figures == () and any("figures are not a list" in g for g in c.gaps)
    c = C.from_design({"protocol": {"metrics": [{"id": "curve", "role": "reference"}, {"id": "value", "role": None}]}})
    assert any("no role for `value`" in g for g in c.gaps)
    c = C.from_design({"protocol": {"metrics": [{"id": "x", "role": "result"},
                                                {"id": "rate", "role": "result", "kind": "proportion", "given": "event"}],
                                    "derived": [{"id": "event", "inputs": ["x"], "kind": "proportion"}]}})
    assert c.result("rate").given == "event"
    c = C.from_design({"protocol": {"grid": {"load": [1, 2]}, "metrics": [{"id": "x", "role": "result"}],
                                    "derived": [{"id": "d", "inputs": ["x"]}, {"id": "d", "inputs": ["x"]}]}})
    assert [d.id for d in c.derived] == ["d"] and any("derived `d` is left out" in g for g in c.gaps)
    nested = C.Checks(oracles=({"case": {"load": 1}},))
    assert nested.model_copy(deep=True).oracles[0] is not nested.oracles[0]


def test_a_plan_says_it_is_in_the_contract_form_and_any_other_is_an_older_plan() -> None:
    older = C.from_design(_old_plan())
    assert older.form == "older" and any("an older plan" in g for g in older.gaps)
    plan = _old_plan()
    plan["protocol"]["form"] = "contract"
    new = C.from_design(plan)
    assert new.form == "contract" and not any("an older plan" in g for g in new.gaps)
    assert C.StudyContract().form == "contract"


def test_a_role_the_plan_does_not_write_is_set_from_its_structure() -> None:
    c = C.from_design({"protocol": {"metrics": [
        {"id": "plain"}, {"id": "curve", "reference": {"formula": "2 * x"}}, {"id": "check_value"},
        {"id": "both", "reference": {"formula": "x"}}, {"id": "said", "role": "timing"},
        {"id": "worded", "estimand": "theory closed-form"}, {"id": "headline"}],
        "oracles": [{"name": "first", "kind": "second_implementation", "measure": "check_value"},
                    {"name": "second", "kind": "invariant", "metric": "check_value"},
                    {"name": "third", "kind": "symmetry", "measure": "both"},
                    {"name": "limit", "kind": "special_case", "measure": "headline"}]}})
    assert [(r.id, r.role, r.measured_by) for r in c.results] == [
        ("plain", "result", ()), ("curve", "result", ()), ("check_value", "diagnostic", ("first", "second")),
        ("both", "result", ("third",)), ("said", "timing", ()), ("worded", "result", ()),
        ("headline", "result", ("limit",))]
    # a formula says what a number is compared with, not what it is: the plan gives no role for `curve` and `both` either
    assert any("no role for `plain`, `curve`, `both`, `worded`, `headline`" in g for g in c.gaps)
    assert any("`check_value` is the measure of the check `first`, `second`" in g for g in c.gaps)
    assert not C.is_routine_gap([g for g in c.gaps if "`check_value`" in g][0])
    assert all(C.is_routine_gap(g) for g in c.gaps if "no role" in g or "older plan" in g)


def test_the_quantity_of_a_special_case_check_is_still_the_result_but_a_violation_check_makes_a_diagnostic() -> None:
    roles = C.raw_roles({"metrics": [{"id": "gain"}, {"id": "gap"}, {"id": "rate", "kind": "ratio"}],
                         "oracles": [{"name": "limit", "kind": "special_case", "measure": "gain"},
                                     {"name": "agree", "kind": "second_implementation", "measure": "gap"}]})
    assert roles == {"gain": "result", "gap": "diagnostic", "rate": "result"}


def test_a_largest_declared_in_the_plan_stays_a_result_of_the_contract() -> None:
    """The contract read a result's kind as `mean` or `proportion` only, so a plan's `largest` metric was left out of the
    study with a gap ("could not be read")."""
    plan = _old_plan()
    plan["protocol"]["metrics"].append({"id": "peak_spread", "kind": "largest", "over": ["run"],
                                        "estimand": "largest spread over the runs", "unit": "a run"})
    c = C.from_design(plan)
    assert {r.id: r.kind for r in c.results}.get("peak_spread") == "largest"
    assert not any("peak_spread" in g for g in c.gaps)
