"""A setting the plan names with a remark ("dose (up, then down; pH = 7)"): the remark's comma and equals sign were read as
the next setting, so the numbers per value of every run were in no record and the figures drawn from them were empty."""
from __future__ import annotations

import math
from typing import Any

from core import in_run, plan

UP = "dose_values (forward ascending, then backward; dose is a placeholder)"
PH = "ph_values (forward, at dose = 0)"


def _design() -> dict[str, Any]:
    return {"hypothesis": "h", "method": f"Each run steps {UP}.", "protocol": {
        "grid": {"strain": ["a", "b"], "dose": [0, 8]},
        "in_each_run": {UP: [0.0, 7.0, 9.0], PH: [5.0, 6.0]},
        "metrics": [{"id": "growth", "kind": "mean", "estimand": "the growth", "unit": "one culture", "depends_on": ["strain", UP]}]}}


def test_a_remark_is_kept_beside_the_name_and_the_name_is_short_everywhere() -> None:
    design = _design()
    kept, short = plan.short_setting_names(design)
    assert short == {UP: "dose_values", PH: "ph_values"}
    p = kept["protocol"]
    assert p["in_each_run"] == {"dose_values": [0.0, 7.0, 9.0], "ph_values": [5.0, 6.0]}
    assert p["metrics"][0]["depends_on"] == ["strain", "dose_values"] and kept["method"] == "Each run steps dose_values."
    assert p["setting_notes"] == {"dose_values": "(forward ascending, then backward; dose is a placeholder)",
                                  "ph_values": "(forward, at dose = 0)"}
    assert design == _design()  # the design given is not changed
    assert plan.normalize_design(kept)[1] is None
    assert plan.short_setting_names(kept) == (kept, {})


def test_a_short_name_or_one_whose_short_form_is_taken_stays() -> None:
    design = {"protocol": {"grid": {"dose": [1, 2], "dose (evening, late)": [3, 4], "growth (at t = 1)": [1, 2], "f(x)": [1, 2],
                                    "low, high": [1, 2], "rate (mM)": [1, 2]},
                           "metrics": [{"id": "growth"}]}}
    assert plan.short_setting_names(design) == (design, {})
    inside = {"protocol": {"grid": {"dose (a, b)": [1, 2], "dose (a, b) late": [1, 2]}}}
    constant = {"protocol": {"grid": {"dose (a, b)": [1, 2]}, "constants": {"dose": 3}}}
    assert plan.short_setting_names(inside) == (inside, {}) and plan.short_setting_names(constant) == (constant, {})
    assert plan.short_setting_names({"protocol": None}) == ({"protocol": None}, {}) and plan.short_setting_names([]) == ([], {})


def test_the_numbers_per_value_are_recorded_whatever_the_setting_is_called() -> None:
    levels = in_run.level_cells({UP: [0.0, 7.0, 9.0], PH: [5.0, 6.0]})
    curve = {in_run.level_key({UP: v}): v / 10 for v in (0.0, 7.0, 9.0)}
    rows = [{"trial": t, "status": "ok", "values": {"onset": 8.0, "growth": curve}} for t in range(2)]
    cells = in_run.summary_cells({"strain": "a"}, "strain=a", 2, rows, levels)
    assert [c["level"][UP] for c in cells[1:]] == [0.0, 7.0, 9.0]
    assert [c["metrics"]["growth"]["values"] for c in cells[1:]] == [[0.0, 0.0], [0.7, 0.7], [0.9, 0.9]]
    assert in_run.read_returned({"growth": {f"{PH}=5": 1.0, f"{PH}=6": math.nan}}, levels, "run_trial")[1] == ""


def test_a_key_is_taken_apart_at_the_names_fi_knows() -> None:
    assert in_run.axes_of_key("gap=80, pitch=74", {"pitch", "gap"}) == ("gap", "pitch")
    assert in_run.axes_of_key(f"{UP}=7,{PH}=5", {UP, PH}) == (UP, PH)
    assert in_run.axes_of_key("rule=a = 1, b = 2", {"rule"}) == ("rule",)
    assert in_run.axes_of_key("n=1,nn=2", {"n", "nn"}) == ("n", "nn")
    assert in_run.axes_of_key("n=1,n=2", {"n"}) is None and in_run.axes_of_key("other=1", {"n"}) is None
    levels = in_run.level_cells({"rule": ["mirror, tuned", "plain"], "gap": [3, 4]})
    assert in_run.axes_of_key("strain=a,dose=7", {"dose"}) == ("dose",)  # a part before the first known name is passed over
    assert in_run.axes_of_key("rule=mirror, tuned,gap=3", {"rule", "gap"}) == ("rule", "gap")
    assert in_run._level_of("gap=3,rule=mirror, tuned", levels) == {"rule": "mirror, tuned", "gap": 3}
    assert in_run._level_of("gap=3,gap=4", levels) is None and in_run._level_of("gap=3,other=1", levels) is None
