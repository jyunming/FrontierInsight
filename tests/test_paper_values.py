"""FI fills every result number a paper states from its own records (core/paper_values.py)."""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from core import paper_values as pv

FIXTURES = Path(__file__).parent / "fixtures" / "paper_values"


def _records(name: str, tmp_path: Path, **kw) -> pv.Records:
    (tmp_path / "raw").mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / name, tmp_path / "raw" / "trials.json")
    rec = pv.load(tmp_path, **kw)
    assert rec is not None
    return rec


@pytest.fixture()
def s2(tmp_path):
    return _records("s2_kinetics_trials.json", tmp_path)


def _declaring_proportions(rec: pv.Records, *ids: str) -> pv.Records:
    """The same records under a plan that declares ``ids`` proportions: only the plan gives a result a binomial interval."""
    from dataclasses import replace

    metrics = [{"id": i, "estimand": f"how often {i} holds", "kind": "proportion", "unit": "one trial"} for i in ids]
    return replace(rec, protocol={**(rec.protocol or {}), "metrics": metrics}, _derived={})


@pytest.fixture()
def s3(tmp_path):
    return _records("s3_kinetics_trials.json", tmp_path)


def _cells(name: str) -> list[dict]:
    return [c for c in json.loads((FIXTURES / name).read_text())["cells"] if c["metrics"]]


def _within_sd(cells, metric, **where) -> float:
    """Independent numpy recomputation: sqrt(sum((n-1) s^2) / sum(n-1)) over the matching settings."""
    use = [np.asarray(c["metrics"][metric]["values"]) for c in cells
           if all(c["cell"][k] == v for k, v in where.items())]
    num = sum((len(x) - 1) * np.var(x, ddof=1) for x in use)
    return float(math.sqrt(num / sum(len(x) - 1 for x in use)))


# --- A1: the five numbers the old check falsely flagged on s2 --------------------------------------------------


KEYS = [
    "{{v:Ea_rel_bias:sd @ noise_sigma=0.01, n_points=5 | %}}",
    "{{v:Ea_rel_bias:sd @ noise_sigma=0.05, n_points=10 | %}}",
    "{{v:Ea_rel_bias:sd @ noise_sigma=0.005, n_points=40 | %}}",
]
POOLED_KEYS = [  # one SD over settings that differ in n_points or noise_sigma
    "{{v:Ea_rel_bias:sd @ noise_sigma=0.01, n_points=all | %}}",
    "{{v:Ea_rel_bias:sd @ noise_sigma=0.05, n_points=all | %}}",
    "{{v:Ea_rel_bias:sd @ noise_sigma=all, n_points=5 | %}}",
    "{{v:Ea_rel_bias:sd @ noise_sigma=all, n_points=10 | %}}",
]


@pytest.mark.parametrize("key", KEYS)
def test_s2_sd_keys_of_one_setting_render_and_match_numpy(s2, key):
    where = {"noise_sigma": float(key.split("noise_sigma=")[1].split(",")[0]),
             "n_points": int(key.split("n_points=")[1].split(" ")[0])}
    got = pv.resolve(key, s2)
    assert got.filled and "(95% chi-square CI " in got.text and got.text.count("%") >= 3
    assert got.numbers[0] == pytest.approx(_within_sd(_cells("s2_kinetics_trials.json"), "Ea_rel_bias", **where))


@pytest.mark.parametrize("key", POOLED_KEYS)
def test_an_sd_over_settings_that_differ_is_not_recorded(s2, key):
    got = pv.resolve(key, s2)
    assert not got.filled and got.hit is not None
    assert "different settings" in got.hit.reason and "sd @ <axis>=each" in got.hit.reason  # tells the writer what to use
    assert not pv.resolve(key.replace(":sd ", ":sd_ci "), s2).filled


def test_s2_ratio_key_of_two_settings_matches_numpy(s2):
    key = "{{v:Ea_rel_bias:sd @ noise_sigma=0.1, n_points=5 | ratio @ noise_sigma=0.005, n_points=5}}"
    got = pv.resolve(key, s2)
    cells = _cells("s2_kinetics_trials.json")
    expected = (_within_sd(cells, "Ea_rel_bias", noise_sigma=0.1, n_points=5)
                / _within_sd(cells, "Ea_rel_bias", noise_sigma=0.005, n_points=5))
    assert got.filled and got.numbers[0] == pytest.approx(expected)
    assert not pv.resolve("{{v:Ea_rel_bias:sd @ noise_sigma=0.1, n_points=all | ratio @ noise_sigma=0.005, n_points=all}}", s2).filled


def test_an_sd_setting_by_setting_is_filled_where_the_pooled_one_is_not(s2):
    cells = _cells("s2_kinetics_trials.json")
    got = pv.resolve("Ea_rel_bias:sd @ noise_sigma=0.01, n_points=each | range", s2)
    each = [_within_sd(cells, "Ea_rel_bias", noise_sigma=0.01, n_points=n) for n in sorted({c["cell"]["n_points"] for c in cells})]
    assert got.filled and got.numbers == [pytest.approx(min(each)), pytest.approx(max(each))]


def test_s2_coverage_wilson_interval_is_two_ends_and_count_is_exact(s2):
    s2 = _declaring_proportions(s2, "coverage_Ea")
    cells = _cells("s2_kinetics_trials.json")
    allv = np.concatenate([c["metrics"]["coverage_Ea"]["values"] for c in cells])
    k, n = int(allv.sum()), len(allv)
    got = pv.resolve("{{v:coverage_Ea:mean_ci @ noise_sigma=all, n_points=all}}", s2)
    assert got.filled and "Wilson CI" in got.text and "±" not in got.text
    settings = len({json.dumps(c["cell"], sort_keys=True) for c in cells})  # the pooled settings differ: the words say so
    assert got.text.startswith(f"{k / n:.4f} (mean over {settings} settings; 95% Wilson CI ") and got.text.endswith(f"; {n} trials)")
    z = 1.959964
    centre = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert f"{centre - half:.4f} to {centre + half:.4f}" in got.text
    assert pv.resolve("coverage_Ea:count @ noise_sigma=all, n_points=all", s2).text == f"{k} of {n}"


def test_a_wilson_interval_never_renders_with_plus_minus(s2):
    s2 = _declaring_proportions(s2, "coverage_Ea")
    # sigma 0.02, n 40: the Wilson interval is not symmetric about the mean
    for form in ("pm", "ci", "mean_ci"):
        got = pv.resolve(f"coverage_Ea:{form} @ noise_sigma=0.02, n_points=40", s2)
        assert got.filled and "±" not in got.text, (form, got.text)
    assert " to " in pv.resolve("coverage_Ea:pm @ noise_sigma=0.02, n_points=40", s2).text


def test_a_t_interval_may_render_with_plus_minus(s2):
    got = pv.resolve("Ea_rel_bias:pm @ noise_sigma=0.02, n_points=40", s2)
    assert got.filled and "±" in got.text


def test_range_over_each_setting(s2):
    got = pv.resolve("{{v:Ea_rel_bias @ noise_sigma=each, n_points=each | range | %}}", s2)
    means = [float(np.mean(c["metrics"]["Ea_rel_bias"]["values"])) * 100 for c in _cells("s2_kinetics_trials.json")]
    assert got.filled and got.text == f"{pv.sig(min(means))}% to {pv.sig(max(means))}%"


def test_marker_round_trip(s2):
    paper = "SD is {{v:Ea_rel_bias:sd @ noise_sigma=0.01, n_points=5 | %}} here."
    filled, hits = pv.fill(paper, s2)
    assert hits == []
    sd = pv.resolve("Ea_rel_bias:sd @ noise_sigma=0.01, n_points=5 | %", s2).text
    assert "chi-square CI" in sd
    assert filled == ("SD is <!-- fi:v {{v:Ea_rel_bias:sd @ noise_sigma=0.01, n_points=5 | %}} -->" + sd +
                      "<!-- /fi:v --> here.")
    assert pv.to_placeholders(filled) == paper
    assert pv.without_marks(filled) == f"SD is {sd} here."


# --- s3: the numbers the old heuristic falsely flagged ------------------------------------------------------------


def test_s3_cells_with_metrics_only_are_used(s3):
    # the file has empty cells carrying more axes; they are not counted and not axes
    raw = json.loads((FIXTURES / "s3_kinetics_trials.json").read_text())["cells"]
    assert any(not c["metrics"] and len(c["cell"]) > 2 for c in raw)
    assert set(s3.axes()) == {"noise_sigma", "n_points"}
    assert pv.resolve("Ea_hat:n @ noise_sigma=0.02, n_points=5", s3).text == "400"


@pytest.mark.parametrize("key, text, where", [
    ("{{v:Ea_hat:sd @ noise_sigma=0.02, n_points=5}}", "1.282", (0.02, 5)),
    ("{{v:Ea_hat:sd @ noise_sigma=0.02, n_points=12}}", "0.748", (0.02, 12)),
    ("{{v:Ea_hat:sd @ noise_sigma=0.02, n_points=40}}", "0.425", (0.02, 40)),
    ("{{v:Ea_hat:sd @ noise_sigma=0.1, n_points=5}}", "5.95", (0.1, 5)),
    ("{{v:Ea_hat @ noise_sigma=0.1, n_points=8}}", "49.48", (0.1, 8)),
])
def test_s3_heuristic_false_flags_render(s3, key, text, where):
    got = pv.resolve(key, s3)
    assert got.filled and got.text.split(" (")[0] == text if ":sd" in key else got.text == text
    (cell,) = [c for c in _cells("s3_kinetics_trials.json") if (c["cell"]["noise_sigma"], c["cell"]["n_points"]) == where]
    x = np.asarray(cell["metrics"]["Ea_hat"]["values"])
    expected = float(np.std(x, ddof=1)) if ":sd" in key else float(np.mean(x))
    assert (got.numbers[0] == pytest.approx(expected)) if ":sd" in key else pv.sig(expected) == text


# --- A2: a key FI cannot fill is "not recorded" and a hit ---------------------------------------------------------


@pytest.mark.parametrize("key, reason", [
    ("{{v:Ea_rel_bias:sd @ noise_sigma=0.01}}", "n_points"),                                  # a missing axis
    ("{{v:Ea_rel_bias:sd @ noise_sigma=0.01, n_points=all, colour=red}}", "colour"),          # unknown axis
    ("{{v:Ea_rel_bias:sd @ noise_sigma=0.03, n_points=all}}", "0.03"),                        # value not in the record
    ("{{v:Ea_hatt @ noise_sigma=all, n_points=all}}", "Ea_hatt"),                             # unknown metric
    ("{{v:Ea_rel_bias:median @ noise_sigma=all, n_points=all}}", "median"),                   # unknown form
    ("{{v:Ea_rel_bias @ noise_sigma=each, n_points=all}}", "reducer"),                        # each without a reducer
    ("{{v:Ea_rel_bias @ noise_sigma=all, n_points=all | range}}", "each"),                    # reducer without each
    ("{{v:Ea_rel_bias:ref @ noise_sigma=all, n_points=all}}", "plan"),                        # no plan, no reference
    ("{{v:Ea_rel_bias @ noise_sigma=all, n_points=all | frobnicate}}", "frobnicate"),         # unknown part
    ("{{v:Ea_rel_bias}}", "@"),                                                                 # no where
])
def test_bad_keys_are_not_recorded_and_a_hit(s2, key, reason):
    got = pv.resolve(key, s2)
    assert got.text == "not recorded" and got.hit is not None
    assert reason in got.hit.reason


def test_unfilled_key_in_a_paper_is_reported_not_guessed(s2):
    filled, hits = pv.fill("A {{v:nope @ noise_sigma=all, n_points=all}} B", s2)
    assert "<!-- fi:v {{v:nope @ noise_sigma=all, n_points=all}} -->not recorded<!-- /fi:v -->" in filled
    assert [h.key for h in hits] == ["nope @ noise_sigma=all, n_points=all"]
    assert "not recorded" in hits[0].text()


def test_no_trial_record_means_every_key_is_not_recorded():
    got = pv.resolve("{{v:x @ a=all}}", None)
    assert got.text == "not recorded" and "no per-setting" in got.hit.reason


# --- rounding ------------------------------------------------------------------------------------------------------


def test_rounding_rules():
    assert pv.sig(6.05, 4) == "6.050"                       # trailing zeros kept
    assert pv.sig(0.99996, 4) == "1.000"
    assert pv.sig(19.6123, 3) == "19.6"
    assert pv.fmt(pv.Measured(19.6123, "ratio")) == "19.6"
    assert pv.fmt(pv.Measured(5609, "int")) == "5609"
    m = pv.Measured(0.9348, "interval", 0.9283, 0.9408, "95% Wilson CI", 6000)
    assert pv.fmt(m) == "0.9348 (95% Wilson CI 0.9283 to 0.9408; 6000 trials)"
    assert pv.fmt(m, "ci") == "0.9283 to 0.9408"
    assert pv.fmt(m, "pm") == "0.9283 to 0.9408"           # not symmetric by the rule: never ±
    t = pv.Measured(1.003, "interval", 0.991, 1.015, "95% t interval of the mean", 30, symmetric=True)
    assert pv.fmt(t, "pm") == "1.003 ± 0.012"


# --- the other forms, against numpy on the s2 record -------------------------------------------------------------


def test_sd_ci_is_a_chi_square_interval():
    assert pv.chi2_quantile(0.975, 10) == pytest.approx(20.4832, rel=1e-4)
    assert pv.chi2_quantile(0.025, 10) == pytest.approx(3.2470, rel=1e-4)


def test_other_scalar_forms(s2):
    cells = _cells("s2_kinetics_trials.json")
    x = np.concatenate([c["metrics"]["Ea_rel_bias"]["values"] for c in cells if c["cell"]["noise_sigma"] == 0.05])
    assert pv.resolve("Ea_rel_bias:se @ noise_sigma=0.05, n_points=all", s2).numbers[0] == pytest.approx(
        np.std(x, ddof=1) / math.sqrt(len(x)))
    assert pv.resolve("Ea_rel_bias:n @ noise_sigma=0.05, n_points=all", s2).text == str(len(x))
    got = pv.resolve("Ea_rel_bias:sd_ci @ noise_sigma=0.05, n_points=5", s2)
    assert got.filled and "chi-square CI" in got.text and "±" not in got.text
    r = pv.resolve("Ea_rel_bias:corr:coverage_Ea @ noise_sigma=0.05, n_points=all", s2)
    y = np.concatenate([c["metrics"]["coverage_Ea"]["values"] for c in cells if c["cell"]["noise_sigma"] == 0.05])
    assert r.numbers[0] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert "Fisher CI" in pv.resolve("Ea_rel_bias:corr_ci:coverage_Ea @ noise_sigma=0.05, n_points=all", s2).text
    d = pv.resolve("Ea_rel_bias @ noise_sigma=0.1, n_points=all | diff @ noise_sigma=0.005, n_points=all", s2)
    lo = np.mean(np.concatenate([c["metrics"]["Ea_rel_bias"]["values"] for c in cells if c["cell"]["noise_sigma"] == 0.005]))
    hi = np.mean(np.concatenate([c["metrics"]["Ea_rel_bias"]["values"] for c in cells if c["cell"]["noise_sigma"] == 0.1]))
    assert d.numbers[0] == pytest.approx(hi - lo)


def test_argmax_and_max_abs(s2):
    got = pv.resolve("Ea_rel_bias:sd @ noise_sigma=each, n_points=5 | argmax", s2)
    assert got.text == "at noise_sigma = 0.1"
    assert pv.resolve("Ea_rel_bias @ noise_sigma=each, n_points=each | max_abs | %", s2).filled


def test_ref_and_count_where_use_the_plan(s2):
    protocol = {"grid": {"noise_sigma": [0.005, 0.01, 0.02, 0.05, 0.1], "n_points": [5, 10, 20, 40]},
                "thresholds": {"nominal_coverage": 0.95},
                "metrics": [{"id": "coverage_Ea", "reference": {"value": "coverage_Ea", "formula": "nominal_coverage"}}]}
    rec = pv.from_cells(s2.cells, protocol)
    got = pv.resolve("coverage_Ea:ref @ noise_sigma=all, n_points=all", rec)
    assert got.filled and got.text == "0.9500"
    words = pv.resolve("coverage_Ea @ noise_sigma=each, n_points=each | count_where:agrees", rec)
    assert words.filled and words.text in pv._WORDS or words.text.isdigit()
    assert pv.resolve("coverage_Ea:rel_diff @ noise_sigma=all, n_points=all", rec).hit is not None


# --- the sheet ----------------------------------------------------------------------------------------------------


def test_sheet_lists_keys_that_resolve_and_is_deterministic(s2):
    text = pv.sheet(s2)
    assert text == pv.sheet(s2)
    keys = [k for k in __import__("re").findall(r"\{\{v:[^{}]+\}\}", text) if "<" not in k]
    assert len(keys) > 40
    assert all(pv.resolve(k, s2).filled for k in keys)
    assert "{{v:Ea_rel_bias:mean_ci @ noise_sigma=0.01, n_points=5}}" in text
    assert "Name every axis" in text


def test_sheet_cap_keeps_the_grammar_and_the_pooled_lines(s2):
    short = pv.sheet(s2, max_lines=10)
    assert len(short) < len(pv.sheet(s2))
    assert "Name every axis" in short and "noise_sigma=all" in short


def test_a_fallback_too_long_to_read_lists_the_plan_s_quantities_first_and_stays_in_its_limit(s2):
    """A real study recorded 447 quantities over 455,292 records: its fallback list was 44,811 lines (16 MB)."""
    whole = pv.sheet(s2, max_lines=10)
    rec = pv.from_cells(s2.cells, {"metrics": [{"id": "coverage_Ea", "kind": "proportion", "estimand": "coverage", "unit": "trial"}]})
    short = pv.sheet(rec, max_lines=10, max_shown=12)
    lines = [line for line in short.splitlines() if line.startswith("- ")]
    assert len(lines) == 12 and len(set(lines)) == 12 and all(line in whole for line in lines)
    assert short.index("coverage_Ea: lowest and highest mean") < short.index("Ea_rel_bias: lowest and highest mean")  # plan first
    assert "noise_sigma=all" in short and "n_points=all" in short  # each axis's pooled lines, in turn
    assert "Name every axis" in short and "any other key can still be placed" in short
    assert pv.sheet(rec, max_lines=10) == pv.sheet(s2, max_lines=10)  # under the limit: as it was


def test_sheet_without_records_says_so():
    assert "none" in pv.sheet(None)


# --- a value each setting sets (a theory line) has no pooled value -------------------------------------------------
# A paper compared the pooled empirical SD of Ea at n = 40 (1.024) with the mean over noise levels of the theory SD
# (0.8023) and wrote "the empirical sd lay above theory at both". Setting by setting, the SD at n = 40 is 0.914 to
# 0.927 of theory, below it at every noise level. The pooled SD is an RMS over the noise levels and the theory's mean
# is an arithmetic mean of values that differ ten-fold, so the pooled comparison reads "above" by construction.

GRID = "sigma={s}, n_points={n}"


@pytest.fixture()
def s5(tmp_path):
    return _records("s5_kinetics_trials.json", tmp_path)


def test_a_value_each_setting_sets_has_no_pooled_mean(s5):
    for form in ("", ":mean_ci", ":sd", ":se"):
        got = pv.resolve(f"Ea_sd_theory{form} @ sigma=all, n_points=40", s5)
        assert not got.filled, form
        assert "differs between the settings" in got.hit.reason and "ratio" in got.hit.reason


def test_a_ratio_to_the_pooled_theory_is_not_filled_either(s5):
    for key in ("Ea_hat:sd @ sigma=all, n_points=40 | ratio Ea_sd_theory",
                "Ea_hat:sd @ sigma=all, n_points=40 | diff Ea_sd_theory",
                "Ea_hat:sd @ sigma=0.1, n_points=all | ratio Ea_sd_theory",
                "Ea_sd_theory @ sigma=each, n_points=all | max"):
        assert not pv.resolve(key, s5).filled, key


def test_the_theory_at_one_setting_and_the_ratio_over_the_settings_fill(s5):
    one = pv.resolve("Ea_sd_theory @ sigma=0.1, n_points=40", s5)
    assert one.filled and one.text == "2.168"
    rng = pv.resolve("Ea_hat:sd @ sigma=each, n_points=40 | ratio Ea_sd_theory | range", s5)
    assert rng.filled and rng.text == "0.914 to 0.927"  # below theory at every noise level
    five = pv.resolve("Ea_hat:sd @ sigma=each, n_points=5 | ratio Ea_sd_theory | range", s5)
    assert five.filled and five.text == "1.20 to 1.26"  # above it at every noise level
    assert pv.resolve("Ea_hat:sd @ sigma=0.05, n_points=40 | ratio Ea_sd_theory", s5).filled


def test_a_value_that_is_the_same_at_every_setting_still_has_a_pooled_mean(s5):
    assert pv.resolve("Ea_true @ sigma=all, n_points=all", s5).text == "50.00"
    assert pv.resolve("corr_b0_b1_theory @ sigma=all, n_points=40", s5).filled
    # A count of trials is not a mean of references.
    assert pv.resolve("Ea_sd_theory:n @ sigma=all, n_points=40", s5).filled


def test_a_measured_value_with_one_trial_per_setting_is_not_taken_for_a_reference():
    cells = [{"cell": {"h": h}, "key": f"h={h}", "planned": 1, "ok": 1, "failed": 0,
              "metrics": {"err": {"values": [h * 2.0]}}} for h in (0.1, 0.2, 0.4)]
    rec = pv.from_cells(cells)
    got = pv.resolve("err @ h=all", rec)
    assert got.filled and got.text == "0.4667 (mean over 3 settings, one run each)"


def test_a_measured_value_that_varies_between_trials_is_not_a_reference(s5):
    assert pv.resolve("Ea_hat @ sigma=all, n_points=40", s5).filled
    assert pv.resolve("cover_Ea @ sigma=all, n_points=40", s5).filled


def test_the_sheet_does_not_offer_a_pooled_theory_and_says_how_to_compare(s5):
    text = pv.sheet(s5, max_lines=10_000)
    assert "{{v:Ea_sd_theory:mean_ci @ sigma=all" not in text and "{{v:Ea_sd_theory @ sigma=all" not in text
    assert "{{v:Ea_sd_theory @ sigma=0.1, n_points=40}} -> 2.168" in text  # no interval around a value a setting sets
    assert "Ea_sd_theory" in text.split("Compare with a value each setting sets")[1]
    keys = [k for k in __import__("re").findall(r"\{\{v:[^{}]+\}\}", text) if "<" not in k]
    assert all(pv.resolve(k, s5).filled for k in keys)


def test_a_study_with_no_such_value_gets_no_extra_sheet_line(s2):
    assert "Compare with a value each setting sets" not in pv.sheet(s2)


# --- FI words the comparison with a theory value itself (`| vs`) ----------------------------------------------------
# A writer who typed "above" beside a correct per-setting key flipped it on the s5 record (n = 40 reads below or level with
# theory at every noise level). With `| vs <theory>` the direction word comes from FI's record, setting by setting, decided
# by the measured value's own 95% interval, so the writer has no word to flip.


def test_vs_words_the_direction_per_setting_from_the_interval(s5):
    five = pv.resolve("Ea_hat:sd @ sigma=each, n_points=5 | vs Ea_sd_theory", s5)
    assert five.filled and five.text.startswith("above the Ea sd theory at all 5 values of sigma")
    assert "(at n_points = 5; 1.20 to 1.26 times it)" in five.text
    forty = pv.resolve("Ea_hat:sd @ sigma=each, n_points=40 | vs Ea_sd_theory", s5)
    assert forty.filled and "above" not in forty.text  # the original wrong word cannot come out
    assert forty.text.startswith("consistent with the Ea sd theory (inside the measured 95% interval) at all 5 values of sigma")
    assert "0.914 to 0.927 times it)" in forty.text


def _lamp(tmp_path, rows, labels=None, summary="A lamp's rated lifetime and what it reaches at each drive current."):
    """Records of a made-up study: a lamp's lifetime (``life_h``) at each drive ``d`` with the maker's value ``rated_h``."""
    cells = [{"cell": {"d": d}, "key": f"d={d}", "planned": len(v), "ok": len(v), "failed": 0,
              "metrics": {"life_h": {"values": v}, "rated_h": {"values": [r] * len(v)}}} for d, v, r in rows]
    protocol = {"metrics": [{"id": "life_h", "kind": "mean"}, {"id": "rated_h", "kind": "mean"}], "grid": {"d": [r[0] for r in rows]},
                "model": {"summary": summary}, **({"labels": labels} if labels else {})}
    return pv.from_cells(cells, protocol)


SKEWED = [1.0] * 12 + [1.2] * 6 + [1.9, 2.6, 3.8]  # its t interval and its percentile bootstrap interval end apart


def test_a_reference_at_the_edge_is_judged_by_the_one_interval_the_paper_prints(tmp_path):
    """A reference inside the printed t interval and outside another interval of the same mean: the comparison, the printed
    interval and what the analysis is given are one and the same interval, so no sentence can say both."""
    from core import stats

    lo, hi = stats.mean_interval(SKEWED)
    edge = lo + 0.02 * (hi - lo)
    rec = _lamp(tmp_path, [(1, SKEWED, edge), (2, SKEWED, lo - 0.01)], {"rated_h": "Rated lifetime (h)", "d": "Drive current (mA)"})
    inside = pv.resolve("life_h @ d=1 | vs rated_h", rec).text
    assert inside.startswith("consistent with the rated lifetime (inside the measured 95% interval)"), inside
    assert pv.resolve("life_h @ d=2 | vs rated_h", rec).text.startswith("above the rated lifetime")
    note = pv.analysis_intervals(rec)
    assert f"- life_h at d = 1: {pv.sig(sum(SKEWED) / len(SKEWED), 5)} ({pv.sig(lo, 5)} to {pv.sig(hi, 5)})" in note, note
    assert "the only intervals of these results" in note and "Student t interval" in note


def test_the_method_of_the_intervals_is_read_from_the_printed_ones_never_from_the_plan(tmp_path):
    rec = _lamp(tmp_path, [(1, SKEWED, 1.0)])
    rec.protocol["ci_method"] = "Percentile bootstrap with 2000 resamples; Clopper-Pearson for shares."
    said = pv.intervals_sentence(rec)
    assert said == "Of the 95% intervals, that of a mean is a Student t interval over the trials that gave a value."
    assert pv.intervals_sentence(None) == "" and pv.analysis_intervals(None) == ""
    alone = _lamp(tmp_path, [(1, [2.0], 1.0)])  # one trial: no interval, so nothing is said of one
    assert pv.intervals_sentence(alone) == "" and pv.analysis_intervals(alone) == ""


def test_vs_names_what_it_compares_in_the_papers_words(tmp_path):
    """The words of a comparison are part of a sentence of the paper: a label of the plan, or the words of a name that has
    none, never an identifier of the code."""
    labelled = _lamp(tmp_path, [(1, SKEWED, 9.0), (2, SKEWED, 9.0)], {"rated_h": "Rated lifetime (h)", "d": "Drive current (mA)"})
    text = pv.resolve("life_h @ d=each | vs rated_h", labelled).text
    assert text.startswith("below the rated lifetime at all 2 values of drive current"), text
    bare = pv.resolve("life_h @ d=each | vs rated_h", _lamp(tmp_path, [(1, SKEWED, 9.0), (2, SKEWED, 9.0)])).text
    assert bare.startswith("below the rated h at all 2 values of d") and "_" not in bare


def test_a_name_keeps_its_capital_inside_a_sentence(tmp_path):
    """The plan's own text tells a common word from a person's name: only the first is ever written small there."""
    rec = _lamp(tmp_path, [(1, SKEWED, 9.0), (2, SKEWED, 9.0)], {"rated_h": "Weibull lifetime (h)", "d": "Drive current (mA)"},
                "The drive current sets the lifetime, which the Weibull law gives.")
    text = pv.resolve("life_h @ d=each | vs rated_h", rec).text
    assert text.startswith("below the Weibull lifetime at all 2 values of drive current"), text
    # an identifier of the code (``weibull``) is no word of the plan's text
    rec.protocol["thresholds"] = {"weibull": 1.0, "kind": "weibull"}
    rec._derived.clear()
    assert "the Weibull lifetime" in pv.resolve("life_h @ d=each | vs rated_h", rec).text


def test_the_writer_is_told_not_to_judge_an_interval_or_name_the_tool():
    assert "whether an interval holds a reference value" in pv.WRITER_RULES
    assert "never say that FI" in pv.WRITER_RULES


def test_vs_counts_a_mixed_outcome(s5):
    got = pv.resolve("Ea_hat:sd @ sigma=each, n_points=each | vs Ea_sd_theory", s5)
    assert got.filled and "of 25 settings" in got.text and "consistent with it at" in got.text


def test_vs_below_when_the_whole_interval_is_under_the_reference(s5):
    got = pv.resolve("Ea_hat @ sigma=each, n_points=40 | vs Ea_sd_theory", s5)  # mean Ea ~50 vs a reference far smaller
    assert got.filled and got.text.startswith("above the Ea sd theory at all 5")
    cells = [{"cell": {"h": h}, "key": f"h={h}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"err": {"values": [1.0, 1.1, 0.9, 1.0]}, "want": {"values": [5.0] * 4}}} for h in (1, 2)]
    low = pv.resolve("err @ h=each | vs want", pv.from_cells(cells))
    assert low.filled and low.text.startswith("below the want at all 2 values of h")


def test_vs_refuses_what_it_cannot_judge(s5):
    for key, why in (
        ("Ea_hat:se @ sigma=each, n_points=40 | vs Ea_true", "has none"),
        ("Ea_hat @ sigma=each, n_points=40 | vs Ea_hat", "measured, not set by the setting"),
        ("Ea_hat:sd @ sigma=each, n_points=40 | vs Ea_sd_theory | range", "add no reducer"),
        ("Ea_hat:sd @ sigma=0.1 | vs Ea_sd_theory", "does not name every axis"),
        ("Ea_hat:sd @ sigma=each, n_points=40 | vs @ sigma=0.1, n_points=40", "not with another setting"),
    ):
        got = pv.resolve(key, s5)
        assert not got.filled and why in got.hit.reason, key


def test_vs_names_one_setting_when_no_axis_is_marked_each(s5):
    one = pv.resolve("Ea_hat:sd @ sigma=0.1, n_points=40 | vs Ea_sd_theory", s5)
    assert one.filled, one.hit
    assert one.text.startswith("consistent with the Ea sd theory (inside the measured 95% interval) at sigma = 0.1, n_points = 40")
    assert " to " not in one.text.split("(")[-1]  # one setting: one ratio, not a range of ratios
    # the same setting taken from the "each" form gives the same verdict
    each = pv.resolve("Ea_hat:sd @ sigma=each, n_points=40 | vs Ea_sd_theory", s5)
    assert "consistent with" in each.text
    cells = [{"cell": {"h": h}, "key": f"h={h}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"err": {"values": [1.0, 1.1, 0.9, 1.0]}, "want": {"values": [5.0] * 4}}} for h in (1, 2)]
    low = pv.resolve("err @ h=2 | vs want", pv.from_cells(cells))
    assert low.filled and low.text.startswith("below the want at h = 2")


def test_vs_takes_a_form_that_carries_its_interval_as_the_statistic_itself(s5):
    for form, plain in (("mean_ci", "mean"), ("sd_ci", "sd")):
        a = pv.resolve(f"Ea_hat:{form} @ sigma=each, n_points=40 | vs Ea_sd_theory", s5)
        b = pv.resolve(f"Ea_hat:{plain} @ sigma=each, n_points=40 | vs Ea_sd_theory", s5)
        assert a.filled and a.text == b.text, (form, a.hit)
    one = pv.resolve("Ea_hat:sd_ci @ sigma=0.1, n_points=40 | vs Ea_sd_theory", s5)
    assert one.filled and "at sigma = 0.1, n_points = 40" in one.text
    assert "has none" in pv.resolve("Ea_hat:se @ sigma=each, n_points=40 | vs Ea_true", s5).hit.reason


def test_vs_with_an_all_axis_and_no_each_is_refused_not_worded_as_one_setting(s5):
    for key in ("Ea_hat:sd @ sigma=all, n_points=40 | vs Ea_sd_theory",
                "Ea_hat:sd_ci @ sigma=all, n_points=40 | vs Ea_sd_theory"):
        got = pv.resolve(key, s5)
        assert not got.filled, key
        assert "pool 5 settings into one interval" in got.hit.reason
        assert "sigma=each" in got.hit.reason and "or give it one value" in got.hit.reason


def test_vs_pooling_unlike_settings_is_refused_where_the_reference_is_the_same_at_each():
    cells = [{"cell": {"h": h}, "key": f"h={h}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"err": {"values": [1.0, 1.1, 0.9, 1.0]}, "want": {"values": [5.0] * 4}}} for h in (1, 2)]
    got = pv.resolve("err @ h=all | vs want", pv.from_cells(cells))
    assert not got.filled and "with h=all it would pool 2 settings into one interval" in got.hit.reason
    assert pv.resolve("err @ h=each | vs want", pv.from_cells(cells)).filled


def _two_step_cells(first: list[float], second: list[float]) -> list[dict]:
    return [{"cell": {"h": h}, "key": f"h={h}", "planned": len(v), "ok": len(v), "failed": 0,
             "metrics": {"err": {"values": v}}} for h, v in ((1, first), (2, second))]


def test_a_mean_over_all_of_an_axis_the_result_changes_with_is_refused():
    changing = pv.from_cells(_two_step_cells([1.0, 1.1, 0.9, 1.0], [5.0, 5.1, 4.9, 5.0]))
    got = pv.resolve("err @ h=all", changing)
    assert not got.filled
    assert "err changes with h (from 1.000 to 5.000 over its values)" in got.hit.reason
    assert "describes none of them: give h one value, or mark it =each" in got.hit.reason
    assert pv.resolve("err @ h=2", changing).filled and pv.resolve("err @ h=each | range", changing).filled


def test_a_mean_over_all_of_an_axis_the_result_does_not_change_with_still_fills():
    same = pv.from_cells(_two_step_cells([1.0, 1.1, 0.9, 1.0], [1.05, 0.95, 1.1, 0.9]))
    assert pv.resolve("err @ h=all", same).filled  # the two intervals overlap
    flat = pv.from_cells(_two_step_cells([2.0], [2.0]))
    flat.drew = False
    assert pv.resolve("err @ h=all", flat).filled  # a deterministic value that is the same at each setting


def test_one_run_each_over_an_axis_is_refused_only_when_no_trial_drew_random_numbers():
    rec = pv.from_cells(_two_step_cells([2.0], [3.0]))
    assert rec.drew is None and pv.resolve("err @ h=all", rec).filled  # the record does not say: today's disclosed pool
    rec.drew = True
    assert "mean over 2 settings, one run each" in pv.resolve("err @ h=all", rec).text  # differences may be noise
    rec.drew = False
    got = pv.resolve("err @ h=all", rec)
    assert not got.filled and "err changes with h (from 2.000 to 3.000 over its values)" in got.hit.reason


def test_vs_with_each_and_all_on_another_axis_keeps_its_behaviour(s5):
    got = pv.resolve("Ea_hat:sd @ sigma=each, n_points=all | vs Ea_sd_theory", s5)
    assert "pool" not in (got.hit.reason if got.hit else "")
    assert got.text == "not recorded" or " values of sigma" in got.text


def test_vs_with_a_varied_axis_left_unnamed_is_still_refused(s5):
    got = pv.resolve("Ea_hat:sd @ n_points=40 | vs Ea_sd_theory", s5)
    assert not got.filled and "does not name every axis" in got.hit.reason


def test_vs_with_a_number_typed_as_the_operand_says_what_to_write_instead(s5):
    for number in ("0.04", "1e-3", "50", "-2.5"):
        got = pv.resolve(f"Ea_hat:sd @ sigma=0.1, n_points=40 | vs {number}", s5)
        assert not got.filled
        assert "vs ref" in got.hit.reason and "{{calc:EXPR}}" in got.hit.reason and number in got.hit.reason, number
        assert "no trials of" not in got.hit.reason
    # a quantity's name that merely starts with a digit-free word is still a result id
    assert "measured, not set" in pv.resolve("Ea_hat @ sigma=each, n_points=40 | vs Ea_hat", s5).hit.reason


def test_vs_ref_with_no_plan_reference_is_still_refused_at_one_setting():
    cells = [{"cell": {"h": h}, "key": f"h={h}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"err": {"values": [1.0, 1.1, 0.9, 1.0]}}} for h in (1, 2)]
    got = pv.resolve("err @ h=2 | vs ref", pv.from_cells(cells))
    assert not got.filled and "not computable at h = 2" in got.hit.reason and "plan" in got.hit.reason


def test_vs_leaves_the_existing_ratio_and_range_forms_alone(s5):
    assert pv.resolve("Ea_hat:sd @ sigma=each, n_points=40 | ratio Ea_sd_theory | range", s5).text == "0.914 to 0.927"
    assert pv.resolve("Ea_hat:sd @ sigma=each, n_points=5 | ratio Ea_sd_theory | range", s5).text == "1.20 to 1.26"
    assert pv.resolve("Ea_sd_theory @ sigma=0.1, n_points=40", s5).text == "2.168"


def test_the_sheet_and_the_rules_tell_the_writer_to_use_vs(s5):
    assert "| vs " in pv.sheet(s5).split("Compare with a value each setting sets")[1]
    rules = " ".join(pv.WRITER_RULES.split())
    assert "| vs <theory value>" in rules and "Do not type above, below" in rules


# --- a quantity FI left out is not offered or filled; an axis named by a sentence is keyed by FI's short name ----------

_SENTENCE = "uncorrected, Bonferroni and Benjamini-Hochberg applied to the same simulated p-values"


def _tiny_cells(axis_names=("m", "method")) -> list[dict]:
    a, b = axis_names
    cells = []
    for m in (20, 200):
        for method in ("uncorrected", "bh"):
            cells.append({"cell": {a: m, b: method}, "key": f"{m}-{method}",
                          "metrics": {"fdr": {"values": [0.04 + m / 10000, 0.05, 0.06, 0.05]},
                                      "bh_fixed_rejections": {"values": [3.0, 3.0, 3.0, 3.0]}}})
    return cells


def _quest(tmp_path: Path, cells, **records) -> Path:
    (tmp_path / "raw").mkdir(parents=True, exist_ok=True)
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (tmp_path / "needs").mkdir(exist_ok=True)
    for name, body in records.items():
        (tmp_path / "needs" / name).write_text(json.dumps(body), encoding="utf-8")
    return tmp_path


def test_a_quantity_the_results_check_left_out_is_not_offered_or_filled(tmp_path):
    q = _quest(tmp_path, _tiny_cells(), **{"RESULT_CHECK.json": {
        "removed_quantities": ["bh_fixed_rejections"], "note": "it is 3 at every setting"}})
    rec = pv.records_of(q, None)
    assert "bh_fixed_rejections" not in rec.metrics()
    assert "bh_fixed_rejections" not in pv.sheet(rec)
    got = pv.resolve("{{v:bh_fixed_rejections:mean @ m=20, method=all}}", rec)
    assert not got.filled and got.text == pv.NOT_RECORDED
    assert "FI left bh_fixed_rejections out of the results" in got.hit.reason and "3 at every setting" in got.hit.reason
    # positive: another quantity of the same record is still offered and filled
    offered = [ln[2:].split(" -> ")[0] for ln in pv.sheet(rec).splitlines() if ln.startswith("- {{v:")]
    assert any("@ m=20, method=bh}}" in key for key in offered) and all(pv.resolve(key, rec).filled for key in offered)


def test_a_quantity_the_typed_number_check_left_out_is_not_filled_and_a_vs_operand_too(tmp_path):
    q = _quest(tmp_path, _tiny_cells(), **{"TYPED_RESULTS_CHECK.json": {
        "removed_quantities": ["bh_fixed_rejections"], "note": "typed into the code"}})
    rec = pv.records_of(q, None)
    assert not pv.resolve("{{v:bh_fixed_rejections @ m=20, method=all}}", rec).filled
    assert not pv.resolve("{{v:fdr @ m=20, method=all | diff bh_fixed_rejections}}", rec).filled
    assert pv.resolve("{{v:fdr @ m=20, method=all}}", rec).filled


def test_without_either_record_nothing_is_left_out(tmp_path):
    rec = pv.records_of(_quest(tmp_path, _tiny_cells()), None)
    assert rec.left_out == {} and "bh_fixed_rejections" in rec.metrics()
    assert pv.resolve("{{v:bh_fixed_rejections @ m=20, method=all}}", rec).filled


def test_one_function_names_what_was_left_out_for_the_analysis_and_the_paper(tmp_path):
    from core import result_checks as rc

    q = _quest(tmp_path, _tiny_cells(), **{"RESULT_CHECK.json": {"removed_quantities": ["a"], "note": "n1"},
                                           "TYPED_RESULTS_CHECK.json": {"removed_quantities": ["b"], "note": "n2"}})
    assert rc.left_out_by_record(q) == {"a": "n1", "b": "n2"}


def test_an_axis_named_by_a_sentence_is_keyed_by_its_short_name(tmp_path):
    cells = _tiny_cells(("m", _SENTENCE))
    q = _quest(tmp_path, cells)
    rec = pv.records_of(q, {"in_each_run": {_SENTENCE: ["uncorrected", "bh"]}})
    assert rec.aliases()[_SENTENCE] == "compared" and rec.aliases()["m"] == "m"
    sheet = pv.sheet(rec)
    assert _SENTENCE not in sheet and "compared=" in sheet
    keys = [k for k in __import__("re").findall(r"\{\{v:[^{}]*\}\}", sheet) if "@" in k and "<" not in k]
    assert keys and all(pv.resolve(k, rec).filled for k in keys)
    assert pv.resolve("{{v:fdr @ m=20, compared=bh}}", rec).filled
    # the short name is told to the writer, not the sentence
    assert "compared" in pv.writer_block(rec).split("The settings it varied:")[1].splitlines()[0]
    # a missing axis is reported by its short name
    assert "compared" in pv.resolve("{{v:fdr @ m=20}}", rec).hit.reason


def test_axes_with_plain_names_are_unchanged_by_the_short_names(tmp_path):
    rec = pv.records_of(_quest(tmp_path, _tiny_cells()), None)
    assert rec.aliases() == {"m": "m", "method": "method"}
    assert pv.resolve("{{v:fdr @ m=20, method=bh}}", rec).filled


def _level_cells(label_for_a: str, with_values: bool) -> list[dict]:
    out = []
    for label, shift in ((label_for_a, 0.0), ("b", 1.0)):
        cell = {"dose": 1, "mode": label}
        vals = [1.0 + shift, 2.0 + shift] if with_values else []
        out.append({"cell": cell, "key": f"dose=1,mode={label}", "level": {"mode": label}, "planned": 2, "ok": len(vals), "failed": 0,
                    "metrics": {"rate": {"values": vals, "trials": list(range(len(vals)))}}})
    return out


def test_a_result_recorded_per_compared_value_is_fillable_when_the_values_name_has_an_equals_sign() -> None:
    protocol = {"metrics": [{"id": "rate", "role": "result", "kind": "mean"}]}
    rec = pv.from_cells(_level_cells("T_0 = 300 (exact)", True), protocol)
    assert "rate" in rec.fillable()
    value = pv.resolve("{{v:rate @ dose=1, mode=T_0 = 300 (exact)}}", rec)
    assert value.filled and value.text.startswith("1.5")


def test_a_result_with_no_value_in_any_trial_is_still_not_fillable() -> None:  # the known positive
    protocol = {"metrics": [{"id": "rate", "role": "result", "kind": "mean"}]}
    rec = pv.from_cells(_level_cells("T_0 = 300 (exact)", False), protocol)
    assert "rate" not in rec.fillable()


# --- a study with one trial per setting is offered no interval key -------------------------------------------------------

def _one_trial_cells() -> list[dict]:
    return [{"cell": {"dose": d, "steps": s}, "key": f"{d}-{s}", "metrics": {"gain": {"values": [d / 10 + s / 1000]}}}
            for d in (1, 2, 3) for s in (16, 64)]


def test_one_trial_per_setting_offers_the_mean_not_an_interval(tmp_path):
    rec = pv.records_of(_quest(tmp_path, _one_trial_cells()), None)
    block = pv.writer_block(rec)
    sheet = pv.sheet(rec)
    assert "{{v:gain @ dose=1, steps=16}}" in sheet and "{{v:gain @ dose=1, steps=all}}" in sheet
    assert ":mean_ci @" not in sheet and ":mean_ci @" not in block.split("The study's quantities")[0]
    assert any(l.startswith("- {{v:gain @ dose=1, steps=all}}") and "mean over 2 settings, one run each" in l for l in sheet.splitlines())
    assert pv.resolve("{{v:gain @ dose=1, steps=16}}", rec).filled
    assert not pv.resolve("{{v:gain:mean_ci @ dose=1, steps=16}}", rec).filled  # the review's handling is unchanged


def test_a_study_with_repeated_trials_is_offered_the_interval_as_before(tmp_path):  # the known positive
    rec = pv.records_of(_quest(tmp_path, _tiny_cells()), None)
    assert ":mean_ci @ m=20, method=bh}}" in pv.sheet(rec)
    assert "{{v:coverage:mean_ci @ noise=0.05, n=20}}" in pv.writer_block(rec)
    assert "one trial in each setting" not in pv.writer_block(rec)


def test_a_pooled_plain_mean_of_one_run_settings_keeps_its_note_in_the_paper(tmp_path):
    rec = pv.records_of(_quest(tmp_path, _one_trial_cells()), None)
    got = pv.resolve("{{v:gain @ dose=1, steps=all}}", rec)
    assert got.filled and got.text == "0.1400 (mean over 2 settings, one run each)", got.text
    assert pv.resolve("{{v:gain @ dose=1, steps=16}}", rec).text == "0.1160"  # one setting: the value itself
    sheet_line = next(l for l in pv.sheet(rec).splitlines() if l.startswith("- {{v:gain @ dose=1, steps=all}}"))
    assert sheet_line.split(" -> ")[1].startswith(got.text)  # the sheet shows what the key fills


def test_a_mixed_study_does_not_offer_its_single_trial_cells_as_plain_means(tmp_path):
    cells = _one_trial_cells()
    cells[0]["metrics"]["gain"]["values"] = [0.1, 0.12, 0.11]  # one setting repeated, five single-trial
    rec = pv.records_of(_quest(tmp_path, cells), None)
    sheet = pv.sheet(rec)
    assert "{{v:gain:mean_ci @ dose=1, steps=16}}" in sheet  # the repeated setting keeps its interval key
    assert "{{v:gain @ dose=2, steps=16}}" not in sheet and "{{v:gain:mean_ci @ dose=2, steps=16}}" not in sheet
    assert "one trial in each setting" not in pv.writer_block(rec)


# --- a result the plan declares exact is printed as the record holds it (backlog -420) ----------------------------------


def _ex_metric(vals):
    return {"values": list(vals), "trials": list(range(len(vals))), "count": len(vals), "total": float(sum(vals)),
            "non_finite": 0}


def _ex_cells(**series):
    n = max(len(v) for v in series.values())
    return [{"cell": {"size": 100, "method": "direct"}, "key": "size=100,method=direct", "planned": n, "ok": n, "failed": 0,
             "metrics": {k: _ex_metric(v) for k, v in series.items()}}]


def _ex_plan(**exact):
    return {"metrics": [{"id": k, "kind": "mean", "estimand": "x", "unit": "run", **({} if v is None else {"exact": v})}
                        for k, v in exact.items()]}


def _ex_text(cells, plan, name):
    return pv.resolve("{{v:" + name + " @ size=100, method=direct}}", pv.from_cells(cells, plan)).text


# the variation table: (series, what the plan says, expected text); each row is a differently shaped result
@pytest.mark.parametrize("values, said, want", [
    ([52817.0], True, "52817"),                                  # a count, one trial
    ([52817.0] * 3, True, "52817"),                              # a count, three identical trials
    ([0.52817] * 3, True, "0.52817"),                            # a share of counts
    ([0.5281700000001] * 3, True, "0.5282"),                     # past six digits: a computed real number, four figures
    ([123456.0], True, "123456"),                                # six digits
    ([0.12345678], False, "0.1235"),                             # a one-trial measurement the plan calls a measurement
    ([0.12345678], None, "0.1235"),                              # no word from the plan, not whole: four figures as before
    ([14281.0], None, "14281"),                                  # no word from the plan, whole: never another whole number
    ([14281.0] * 2, False, "14280"),                         # the plan calls it a measurement: believed
    ([2.16834067696] * 2, True, "2.168"),                       # exact, but its last digits are the machine's
    ([2.16834067696] * 2, None, "2.168"),                        # undeclared and not whole: four figures, as before
    ([1.2345678, 1.2445678, 1.2145678], True, "1.231"),         # declared exact but the trials differ: measured, 4 figures
])
def test_exact_is_what_the_plan_says_and_the_record_agrees(values, said, want):
    assert _ex_text(_ex_cells(tally=values), _ex_plan(tally=said), "tally") == want


def test_declared_exact_with_differing_trials_is_logged(caplog):
    with caplog.at_level("WARNING"):
        _ex_text(_ex_cells(tally=[1.0, 2.0, 4.0]), _ex_plan(tally=True), "tally")
    assert "declared exact, but its trials differ" in caplog.text


def test_a_measurement_keeps_its_four_figures_and_interval():
    cells = _ex_cells(tally=[52817.0] * 3, noisy=[1.2345678, 1.2445678, 1.2145678])
    plan = _ex_plan(tally=True, noisy=False)
    rec = pv.from_cells(cells, plan)
    assert pv.resolve("{{v:noisy @ size=100, method=direct}}", rec).text == "1.231"
    noisy = pv.resolve("{{v:noisy:mean_ci @ size=100, method=direct}}", rec)  # the known positive: unchanged
    assert noisy.filled and "1.23" in noisy.text and "1.2312" not in noisy.text


def _ex_two(a, b, plan):
    cells = _ex_cells(tally=[a])
    cells.append({**cells[0], "cell": {"size": 100, "method": "other"}, "key": "size=100,method=other",
                  "metrics": {"tally": _ex_metric([b])}})
    return pv.from_cells(cells, plan)


def test_range_with_a_declared_exact_end_prints_both_ends_in_full():
    got = pv.resolve("{{v:tally @ size=100, method=each | range}}", _ex_two(52817.0, 41.0, _ex_plan(tally=True)))
    assert got.filled and got.text == "41 to 52817"
    got = pv.resolve("{{v:tally @ size=100, method=each | range}}", _ex_two(0.14281, 0.33333, _ex_plan(tally=True)))
    assert got.filled and got.text == "0.14281 to 0.33333"


def test_range_with_no_word_from_the_plan_keeps_a_non_whole_end_at_four_figures():
    got = pv.resolve("{{v:tally @ size=100, method=each | range}}", _ex_two(52817.0, 0.33333, _ex_plan(tally=None)))
    assert got.filled and got.text == "0.3333 to 52817"


def test_metric_spec_and_contract_carry_exact():
    from core import contract, metric_spec

    base = {"id": "tally", "kind": "mean", "estimand": "x", "unit": "run"}
    ok, why = metric_spec.normalize([{**base, "exact": True}])
    assert why is None and ok[0]["exact"] is True
    for bad in ("yes", 1, "true"):
        assert metric_spec.normalize([{**base, "exact": bad}])[0] is None
    assert metric_spec.normalize([base])[1] is None  # left out is allowed


@pytest.mark.parametrize("x, want", [
    (0.123456789012345, "0.1235"),   # past six digits: four figures
    (1e15, "1000000000000000"),
    (123456789012345678.0, "123456789012345680"),  # the float's own integer value, in full
    (0.30000000000000004, "0.3000"),
    (0.0712345, "0.0712345"),
    (0.07123456, "0.07123"),
    (-0.0, "0"),
    (2.0, "2"),
])
def test_exact_text_is_the_value_as_a_paper_prints_it(x, want):
    assert pv.exact_text(x) == want


def test_exact_percent_adds_no_float_noise():
    m = pv.Measured(kind="exact", value=0.0712345)
    assert pv.fmt(m, percent=True) == "7.12345%"


@pytest.mark.parametrize("x, want", [
    (0.123400000000001, "0.1234"),   # the machine's own last digits are not printed
    (0.30000000000000004, "0.3000"),
])
def test_exact_through_fmt_prints_no_machine_digits(x, want):
    assert pv.fmt(pv.Measured(kind="exact", value=x)) == want


def test_exact_metric_filled_into_the_paper_prints_no_machine_digits():
    cells = _ex_cells(tally=[0.30000000000000004] * 2)
    assert _ex_text(cells, _ex_plan(tally=True), "tally") == "0.3000"


def test_an_interval_of_round_off_alone_is_not_printed_to_seventeen_digits():
    v = 0.46368070117063159
    assert pv.interval_places(v, v - 1.7e-16, v + 1.7e-16) == ("0.463681",) * 3
    assert pv.interval_places(0.5, 0.5 - 2e-7, 0.5 + 2e-7)[0] == "0.50000000"  # a real interval, however narrow, is kept


def test_the_true_value_of_a_result_without_a_reference_is_its_reference_value() -> None:
    protocol = {
        "constants": {"x_true": 10.0},
        "metrics": [
            {"id": "x_hat", "kind": "mean",
             "known_value": {"true_value": "x_true", "estimate": "x_hat", "standard_error": "x_se", "level": 0.95}},
            {"id": "y_hat", "kind": "mean",
             "known_value": {"true_value": "y_true", "estimate": "y_hat", "standard_error": "y_se", "level": 0.95}},
        ],
    }
    assert pv.known_truth(protocol, "x_hat") == 10.0
    assert pv.known_truth(protocol, "y_hat") is None  # y_true is no fixed number of the plan
    assert pv.known_truth(protocol, "nothing") is None


def test_the_values_of_a_setting_are_those_of_the_cells_that_carry_the_result() -> None:
    def cell(dt, ang, vals):
        return {"cell": {"dt": dt, "ang": ang}, "key": f"dt={dt},ang={ang}", "planned": 2, "ok": 2, "failed": 0,
                "metrics": {"m": {"values": vals, "trials": list(range(len(vals))), "count": len(vals), "total": 0.0,
                                  "non_finite": 0}}}
    later = pv.from_cells([cell(2, 1, [1.0]), cell(3, 1, [1.0])])
    assert later.values_of("m", "dt") == [2, 3]
    assert later.values_of("m", "missing_axis") == []


def test_a_setting_written_with_a_leading_zero_is_read_as_the_text_the_record_holds():
    """A setting value the record holds as text ("01", a transition named by its two levels) is not the number 1: a key
    that names it fills the stored value. Known positives: a numeric setting still matches by number, and a key naming a
    value the record does not hold still fails."""
    cells = [{"cell": {"transition": t}, "key": f"transition={t}", "planned": 2, "ok": 2, "failed": 0,
              "metrics": {"gap": {"values": [v, v + 0.1]}}} for t, v in (("01", 1.0), ("12", 3.0))]
    rec = pv.from_cells(cells)
    got = pv.resolve("gap @ transition=01", rec)
    assert got.filled and got.text.startswith("1.05"), got.text
    assert pv.resolve("gap @ transition=12", rec).filled
    assert not pv.resolve("gap @ transition=1", rec).filled, "a setting held as the text 01 is not the number 1"
    assert not pv.resolve("gap @ transition=02", rec).filled
    numeric = pv.from_cells([{"cell": {"h": h}, "key": f"h={h}", "planned": 2, "ok": 2, "failed": 0,
                              "metrics": {"err": {"values": [h, h]}}} for h in (1, 2)])
    assert pv.resolve("err @ h=1", numeric).filled and pv.resolve("err @ h=1.0", numeric).filled
    assert pv.resolve("err @ h=01", numeric).filled, "a setting held as a number is read by number"


# --- a result the plan declares the largest of several candidates (core/extremes.py) ----------------------------------

def _top_records(select_by: bool = False) -> pv.Records:
    # Two runs per setting at different designs: the trials' mean is the value of neither design.
    cells = []
    for t, a, b in ((300, 1.0, 2.0), (350, 4.0, 3.0)):
        metrics = {"peak_yield": {"values": [a, b], "trials": [0, 1]},
                   "peak_yield_error": {"values": [0.01, 0.01], "trials": [0, 1]},
                   "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]}}
        if select_by:
            metrics["pick_value"] = {"values": [9.0, 1.0], "trials": [0, 1]}
        cells.append({"cell": {"temperature": t}, "key": f"temperature={t}", "metrics": metrics})
    spec = {"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}
    if select_by:
        spec["select_by"] = "pick_value"
    return pv.from_cells(cells, {"grid": {"temperature": [300, 350]}, "metrics": [spec]})


def test_a_plain_key_on_a_declared_largest_reads_fis_value_not_the_mean() -> None:
    rec = _top_records()
    got = pv.resolve("{{v:peak_yield @ temperature=300}}", rec)
    assert got.filled and got.text.startswith("at least 1.98") and "of 2 candidates" in got.text
    assert got.numbers[0] == pytest.approx(2.0 - 1.95996 * 0.01, abs=1e-4)
    split = pv.resolve("{{v:peak_yield @ temperature=300}}", _top_records(select_by=True))
    # the candidate picked on the separate sample, with its interval; run 1's design is confirmed above it and named
    assert split.text == ("1.000 (95% CI 0.980 to 1.020) (the candidate picked on a separate sample, one of 2 candidates; "
                          "higher, among the designs found: 2.000 at temperature = 300, run 1)"), split.text


def test_reducers_on_a_declared_largest_read_fis_values() -> None:
    rec = _top_records()
    top = pv.resolve("{{v:peak_yield @ temperature=each | max}}", rec)
    assert top.text.startswith("at least 3.9") and "of 4 candidates judged together over the settings" in top.text
    spread = pv.resolve("{{v:peak_yield @ temperature=each | range}}", rec)
    assert spread.text == "1.980 to 3.980 (at least, in each setting)"
    where = pv.resolve("{{v:peak_yield @ temperature=each | argmax}}", rec)
    assert where.text == ("at temperature = 350 (the largest of 4 candidates judged together over the settings; picked on "
                          "the same data)"), where.text
    assert not pv.resolve("{{v:peak_yield @ temperature=each | min}}", rec).filled
    assert not pv.resolve("{{v:peak_yield:sd @ temperature=300}}", rec).filled
    assert pv.resolve("{{v:peak_yield:n @ temperature=300}}", rec).text == "2"


def _two_methods(select_by: bool = False) -> pv.Records:
    # Each method ran two designs (design records 3 and 7): the mean of a method's two runs is the value of neither design.
    cells = []
    for m, v in (("plain", 1.0), ("tuned", 2.0)):
        metrics = {"peak_yield": {"values": [v, v + 0.4], "trials": [0, 1]},
                   "peak_yield_error": {"values": [0.01, 0.01], "trials": [0, 1]},
                   "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]}}
        if select_by:
            metrics["pick_value"] = {"values": [9.0, 1.0], "trials": [0, 1]}
        cells.append({"cell": {"temperature": 300, "method": m}, "key": f"temperature=300,method={m}", "metrics": metrics})
    spec = {"id": "peak_yield", "kind": "largest", "over": ["method"], "estimand": "e", "unit": "u"}
    if select_by:
        spec["select_by"] = "pick_value"
    return pv.from_cells(cells, {"grid": {"temperature": [300], "method": ["plain", "tuned"]}, "metrics": [spec]})


def test_a_key_naming_one_value_of_the_axis_a_largest_is_over_reads_fis_value_over_that_values_candidates() -> None:
    rec = _two_methods()
    one = pv.resolve("{{v:peak_yield @ temperature=300, method=plain}}", rec)
    # the largest of that method's two designs (1.0 and 1.4), never their mean 1.2
    assert one.text.startswith("at least 1.38") and "of 2 candidates" in one.text, one.text
    assert one.numbers[0] == pytest.approx(1.4 - 1.95996 * 0.01, abs=1e-4)
    assert pv.resolve("{{v:peak_yield:mean_ci @ temperature=300, method=plain}}", rec).text == one.text
    top = pv.resolve("{{v:peak_yield @ temperature=300, method=all}}", rec)
    assert top.text.startswith("at least 2.3") and "of 4 candidates" in top.text, "over the methods: FI's value"
    # with the plan's selection sample, the pick among that method's candidates is made on it
    split = pv.resolve("{{v:peak_yield @ temperature=300, method=plain}}", _two_methods(select_by=True))
    assert split.text.startswith("1.000 (95% CI 0.980 to 1.020) (the candidate picked on a separate sample, one of 2 "
                                 "candidates;"), split.text
    assert "higher, among the designs found: 1.400 at method = plain, run 1" in split.text, split.text
    # | max and | range over the other settings read the same candidates
    assert pv.resolve("{{v:peak_yield @ temperature=each, method=plain | max}}", rec).text.startswith("at least 1.38")
    # the record's n still counts that method's runs
    assert pv.resolve("{{v:peak_yield:n @ temperature=300, method=plain}}", rec).text == "2"


def test_a_declared_largest_says_the_candidates_left_out_for_no_recorded_error() -> None:
    cells = [{"cell": {"temperature": 300}, "key": "temperature=300",
              "metrics": {"peak_yield": {"values": [1.0, 1.4], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.01, 0.0], "trials": [0, 1]},
                          "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]}}}]
    spec = {"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}
    got = pv.resolve("{{v:peak_yield @ temperature=300}}", pv.from_cells(cells, {"grid": {"temperature": [300]}, "metrics": [spec]}))
    assert got.text.startswith("at least 0.98"), got.text
    assert "one candidate judged" in got.text and "1 of 2 candidates had no recorded error above 0" in got.text, got.text


def _split_records(second: float) -> pv.Records:
    # The pick (run 0, picked on the selection sample) is 5.00 +- 0.05; run 1 ran another design. At 5.60 +- 0.01 its
    # confirmed value is above the pick's interval (P2); at 5.01 it is level with it (N2).
    cells = [{"cell": {"temperature": 300}, "key": "temperature=300",
              "metrics": {"peak_yield": {"values": [5.00, second], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.05, 0.01], "trials": [0, 1]},
                          "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]},
                          "pick_value": {"values": [6.0, 5.5], "trials": [0, 1]}}}]
    spec = {"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_value"}
    return pv.from_cells(cells, {"grid": {"temperature": [300, 350]}, "metrics": [spec]})


def test_a_split_pick_names_the_higher_designs_found_beside_its_value() -> None:
    got = pv.resolve("{{v:peak_yield @ temperature=300}}", _split_records(5.60))
    assert got.filled and got.text.startswith("5.000 (95% CI 4.902 to 5.098) (the candidate picked on a separate sample, "
                                              "one of 2 candidates;"), got.text
    assert "higher, among the designs found: 5.600 at temperature = 300, run 1" in got.text, got.text
    level = pv.resolve("{{v:peak_yield @ temperature=300}}", _split_records(5.01))
    # no candidate is confirmed above the pick: no higher design is named, but the value still says it is one picked candidate
    assert level.text == ("5.000 (95% CI 4.902 to 5.098) (the candidate picked on a separate sample, one of 2 "
                          "candidates)"), level.text


def test_range_and_argmax_on_a_declared_largest_say_how_it_was_found_and_the_candidates_left_out() -> None:
    cells = [{"cell": {"temperature": t}, "key": f"temperature={t}",
              "metrics": {"peak_yield": {"values": [a, b], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.01, 0.0], "trials": [0, 1]},
                          "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]}}}
             for t, a, b in ((300, 1.0, 2.0), (350, 4.0, 3.0))]
    spec = {"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}
    rec = pv.from_cells(cells, {"grid": {"temperature": [300, 350]}, "metrics": [spec]})
    top = pv.resolve("{{v:peak_yield @ temperature=each | max}}", rec)
    left = "2 of 4 candidates had no recorded error above 0 and were not judged"
    assert left in top.text, top.text
    spread = pv.resolve("{{v:peak_yield @ temperature=each | range}}", rec)
    assert spread.text == f"0.9835 to 3.983 (at least, in each setting; {left})", spread.text
    where = pv.resolve("{{v:peak_yield @ temperature=each | argmax}}", rec)
    assert where.text.startswith("at temperature = 350 (") and "picked on the same data" in where.text, where.text
    assert "the largest of 2 candidates judged together over the settings" in where.text and left in where.text, where.text


def test_max_abs_on_a_declared_largest_is_refused_not_a_mean() -> None:
    got = pv.resolve("{{v:peak_yield @ temperature=each, method=each | max_abs}}", _two_methods())
    assert not got.filled, got.text


def _flag_records(values: dict[int, list[float]], select_by: bool = False) -> pv.Records:
    # A sorting study at two input sizes; `over_limit` is 1 when a run went over its time limit, 0 otherwise (physical range
    # 0..1). The code returned a tiny error for it, and none for one run of each size.
    cells = []
    for size, vals in values.items():
        n = len(vals)
        metrics = {"over_limit": {"values": list(vals), "trials": list(range(n))},
                   "over_limit_error": {"values": [2e-17] * (n - 1) + [0.0], "trials": list(range(n))}}
        if select_by:
            metrics["pick_score"] = {"values": [0.9] + [0.1] * (n - 1), "trials": list(range(n))}
        cells.append({"cell": {"size": size}, "key": f"size={size}", "metrics": metrics})
    spec = {"id": "over_limit", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u",
            "range": {"min": 0, "max": 1, "physical": True, "unit": "yes/no"}}
    if select_by:
        spec["select_by"] = "pick_score"
    return pv.from_cells(cells, {"grid": {"size": sorted(values)}, "metrics": [spec]})


def test_a_zero_one_largest_over_the_settings_is_said_as_a_count_never_at_least() -> None:
    rec = _flag_records({100: [0.0, 0.0], 200: [0.0, 0.0]}, select_by=True)
    for key in ("{{v:over_limit @ size=all}}", "{{v:over_limit:mean_ci @ size=all}}", "{{v:over_limit @ size=each | max}}"):
        got = pv.resolve(key, rec)
        assert got.filled and got.text == "0 (0 in all 4 runs, 4 candidates)", (key, got.text)
        assert got.numbers == [0.0], got.numbers
    some = pv.resolve("{{v:over_limit @ size=all}}", _flag_records({100: [0.0, 1.0], 200: [0.0, 0.0]}))
    assert some.text == "1 (1 in 1 of the 4 runs, 0 in the other 3, 4 candidates)", some.text


def test_a_zero_one_largest_at_one_setting_says_the_pick_and_the_groups_count() -> None:
    got = pv.resolve("{{v:over_limit @ size=100}}", _flag_records({100: [0.0, 1.0], 200: [0.0, 0.0]}, select_by=True))
    assert got.text == ("0 (the candidate picked on `pick_score`: 0 in its one run; 1 in 1 of the group's 2 runs, 0 in the "
                        "other 1 (2 candidates))"), got.text
    assert got.numbers == [0.0]


def test_range_and_argmax_of_a_zero_one_largest_say_no_at_least() -> None:
    rec = _flag_records({100: [0.0, 1.0], 200: [0.0, 0.0]})
    spread = pv.resolve("{{v:over_limit @ size=each | range}}", rec)
    assert spread.filled and spread.text == "0 to 1", spread.text
    where = pv.resolve("{{v:over_limit @ size=each | argmax}}", rec)
    assert not where.filled and "1 in 1 of the 4 runs" in where.hit.reason, where


def test_the_range_of_a_zero_one_split_pick_names_the_1_it_did_not_pick() -> None:
    # at size 100 the pick (best on the selection sample) gave 0 and another run gave 1; size 200 is all 0. The range of the
    # picks is 0 to 0, and the 1 is said beside it, as a design found past any pick is.
    cells = [{"cell": {"size": s}, "key": f"size={s}",
              "metrics": {"over_limit": {"values": vals, "trials": [0, 1]},
                          "over_limit_error": {"values": [2e-17, 1e-17], "trials": [0, 1]},
                          "pick_score": {"values": [0.9, 0.1], "trials": [0, 1]}}}
             for s, vals in ((100, [0.0, 1.0]), (200, [0.0, 0.0]))]
    spec = {"id": "over_limit", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_score",
            "range": {"min": 0, "max": 1, "physical": True, "unit": "yes/no"}}
    rec = pv.from_cells(cells, {"grid": {"size": [100, 200]}, "metrics": [spec]})
    got = pv.resolve("{{v:over_limit @ size=each | range}}", rec)
    # each end is the candidate picked on `pick_score` (one of 2), said as the plain key says it, never as a mean of its runs
    assert got.filled and got.text == ("0 to 0 (in each setting, the candidate picked on `pick_score`; higher, among the "
                                       "designs found: 1 at size = 100, run 1)"), got.text


def test_the_range_of_counted_picks_counts_the_settings_whose_value_is_a_pick_of_several() -> None:
    # size 100: a pick of 2 candidates; size 200: one run, so one candidate and no pick of several. As for a split pick, only
    # the setting picked from two or more candidates is said to be a pick, and no setting is called a bound; the one-candidate setting is not called a pick by its own plain key either
    cells = [{"cell": {"size": 100}, "key": "size=100",
              "metrics": {"over_limit": {"values": [0.0, 1.0], "trials": [0, 1]},
                          "over_limit_error": {"values": [2e-17, 1e-17], "trials": [0, 1]},
                          "pick_score": {"values": [0.9, 0.1], "trials": [0, 1]}}},
             {"cell": {"size": 200}, "key": "size=200",
              "metrics": {"over_limit": {"values": [0.0], "trials": [0]},
                          "over_limit_error": {"values": [2e-17], "trials": [0]},
                          "pick_score": {"values": [0.5], "trials": [0]}}}]
    spec = {"id": "over_limit", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_score",
            "range": {"min": 0, "max": 1, "physical": True, "unit": "yes/no"}}
    rec = pv.from_cells(cells, {"grid": {"size": [100, 200]}, "metrics": [spec]})
    got = pv.resolve("{{v:over_limit @ size=each | range}}", rec)
    assert got.filled and got.text == ("0 to 0 (in 1 of the 2 settings, the candidate picked on `pick_score`; higher, among "
                                       "the designs found: 1 at size = 100, run 1)"), got.text
    assert "at least" not in got.text
    assert "picked" not in pv.resolve("{{v:over_limit @ size=200}}", rec).text


def test_a_counted_pick_says_the_candidates_that_returned_no_selection_value() -> None:
    # as a split pick says them: the run with no `pick_score` could not be picked
    cells = [{"cell": {"size": s}, "key": f"size={s}",
              "metrics": {"over_limit": {"values": [0.0, 1.0, 0.0], "trials": [0, 1, 2]},
                          "over_limit_error": {"values": [2e-17] * 3, "trials": [0, 1, 2]},
                          "pick_score": {"values": [0.9, None, 0.1], "trials": [0, 1, 2]}}}
             for s in (100, 200)]
    spec = {"id": "over_limit", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_score",
            "range": {"min": 0, "max": 1, "physical": True, "unit": "yes/no"}}
    rec = pv.from_cells(cells, {"grid": {"size": [100, 200]}, "metrics": [spec]})
    got = pv.resolve("{{v:over_limit @ size=100}}", rec)
    assert got.text == ("0 (the candidate picked on `pick_score`: 0 in its one run; 1 in 1 of the group's 3 runs, 0 in the "
                        "other 2 (3 candidates); 1 of the 3 candidates returned no selection value)"), got.text


def _materials_records(kind: str = "largest", design: dict | None = None, percent_plan: bool = False) -> pv.Records:
    # A yield at two temperatures from two materials, the largest over the material: one candidate per material and
    # temperature, so the settings alone tell the candidates apart. ``design`` gives a setting's ``design_from`` (which
    # design its rows ran at, as a search study's record holds it).
    values = {(300, "A"): 0.50, (300, "B"): 0.60, (350, "A"): 0.55, (350, "B"): 0.585}
    if kind == "smallest":
        values = {k: 1.0 - v for k, v in values.items()}
    cells = [{"cell": {"temperature": t, "material": m}, "key": f"temperature={t},material={m}",
              "metrics": {"peak_yield": {"values": [v], "trials": [0]}, "peak_yield_error": {"values": [0.004], "trials": [0]}},
              **({"design_from": design[(t, m)]} if design else {})}
             for (t, m), v in values.items()]
    spec = {"id": "peak_yield", "kind": kind, "over": ["run", "material"], "estimand": "e", "unit": "u"}
    return pv.from_cells(cells, {"grid": {"temperature": [300, 350], "material": ["A", "B"]}, "metrics": [spec]})


def test_an_at_least_value_over_several_groups_names_its_point_and_where_it_is() -> None:
    rec = _materials_records()
    whole = pv.resolve("{{v:peak_yield @ temperature=all, material=all}}", rec)
    assert whole.text == ("at least 0.5910 (the largest of 4 candidates judged together over the settings; from the candidate "
                          "at temperature = 300, material = B, which gives 0.6000; 2 of the 4 candidates are not shown to fall below 0.5910)"), \
        whole.text
    top = pv.resolve("{{v:peak_yield @ temperature=each, material=all | max}}", rec)
    assert top.text == whole.text, top.text
    # one temperature: only the material tells its candidates apart
    one = pv.resolve("{{v:peak_yield @ temperature=300, material=all}}", rec)
    assert one.text == ("at least 0.5921 (the largest of 2 candidates judged together; from the candidate at material = B, "
                        "which gives 0.6000)"), one.text
    # two candidates at each setting: the setting names the point, and no runs are listed
    runs = pv.resolve("{{v:peak_yield @ temperature=all}}", _top_records())
    assert runs.text.endswith("; from the candidate at temperature = 350, which gives 4.000)"), runs.text
    assert "run" not in runs.text
    # as a percent, the point is a percent too
    percent = pv.resolve("{{v:peak_yield @ temperature=all, material=all | %}}", rec)
    assert percent.text == ("at least 59.10% (the largest of 4 candidates judged together over the settings; from the "
                            "candidate at temperature = 300, material = B, which gives 60.00%; 2 of the 4 candidates are not "
                            "shown to fall below 59.10%)"), percent.text


def test_an_at_most_value_over_several_groups_names_its_point_and_where_it_is() -> None:
    got = pv.resolve("{{v:peak_yield @ temperature=all, material=all}}", _materials_records("smallest"))
    assert got.text == ("at most 0.4090 (the smallest of 4 candidates judged together over the settings; from the candidate "
                        "at temperature = 300, material = B, which gives 0.4000; 2 of the 4 candidates are not shown to rise above "
                        "0.4090)"), got.text


def test_where_a_largest_is_and_a_single_candidate_read_as_before() -> None:
    rec = _materials_records()
    # | argmax already says where: its words are those written before the point words
    where = pv.resolve("{{v:peak_yield @ temperature=each, material=all | argmax}}", rec)
    assert where.text == ("at temperature = 300, material = B (the largest of 4 candidates judged together over the settings; "
                          "picked on the same data)"), where.text
    assert pv.resolve("{{v:peak_yield @ temperature=300, material=A}}", rec).text == "0.5000 (95% CI 0.4922 to 0.5078)"
    assert pv.resolve("{{v:peak_yield @ temperature=each, material=all | range}}", rec).text == (
        "0.5771 to 0.5921 (at least, in each setting)")


def test_a_value_of_a_study_without_randomness_has_a_numerical_error_not_a_confidence_interval() -> None:
    rec = _materials_records()
    key = "{{v:peak_yield @ temperature=300, material=A}}"
    assert "95% CI" in pv.resolve(key, rec).text  # not known, or drawn: as before
    rec.drew = True
    assert "95% CI" in pv.resolve(key, rec).text
    rec.drew = False
    assert pv.resolve(key, rec).text == "0.5000 (0.4922 to 0.5078 with its numerical error)"


def test_the_largest_of_a_study_without_randomness_leads_with_what_was_measured() -> None:
    """A reader met "at least 42.23 (... 5 of the 14 candidates give 50.00 ...)": a number no run gave, before the one five
    runs did. Without random numbers the measured largest leads and the bound says how far the numerical errors reach."""
    rec = _materials_records()
    rec.drew = False
    assert pv.resolve("{{v:peak_yield @ temperature=all, material=all}}", rec).text == (
        "0.600 (the largest of 4, at temperature = 300, material = B; "
        "at least 0.591 with the numerical errors)")
    assert pv.resolve("{{v:peak_yield @ temperature=300, material=all | %}}", rec).text == (
        "60.00% (the largest of 2, at material = B; at least 59.21% with the "
        "numerical errors)")
    assert pv.resolve("{{v:peak_yield @ temperature=each, material=all | range}}", rec).text == (
        "0.5850 to 0.6000 (in each setting, the largest measured over its candidates)")
    low = _materials_records("smallest")
    low.drew = False
    assert pv.resolve("{{v:peak_yield @ temperature=all, material=all}}", low).text == (
        "0.400 (the smallest of 4, at temperature = 300, material = B; "
        "at most 0.409 with the numerical errors)")
    for drew in (None, True):  # a study with random numbers, or one that does not say, keeps the bound first
        rec.drew = drew
        assert pv.resolve("{{v:peak_yield @ temperature=all, material=all}}", rec).text.startswith("at least 0.5910 ")


def test_the_papers_text_leaves_out_what_says_nothing_more_of_a_measured_largest() -> None:
    """A table cell read "1 (the largest of 4; all 4 candidates give it; at least 1 with the numerical errors)"."""
    rec = _materials_records()
    rec.drew = False
    entry = {"how": "at_least", "kind": "largest", "m": 4, "value": 1.0, "bound": 1.0, "se": 0.0,
             "winner": {"at": {"t": 1}}, "candidates": [{"at": {"t": n}, "value": 1.0, "se": 1e-9} for n in range(4)]}
    got = pv._extreme_measured(entry, "largest", False, rec=rec, metric="peak_yield")
    assert got.brief_note == " (the largest of 4)" and "all 4 candidates give it" in got.note
    value = pv.resolve("{{v:peak_yield @ temperature=all, material=all}}", rec)
    assert not value.brief, "a place and a bound that reads another number are said in the text too"


def test_the_place_of_a_largest_is_said_in_the_plans_words() -> None:
    """Every referee of one paper objected to names of the code ("at speed_mm_s = 5") in its Abstract."""
    rec = _materials_records()
    rec.drew = False
    rec.protocol = {**rec.protocol, "labels": {"temperature": "Temperature $T$ (K)", "material": "Material (A or B)"}}
    text = pv.resolve("{{v:peak_yield @ temperature=all, material=all}}", rec).text
    assert "at temperature $T$ = 300 K, material = B;" in text
    assert pv._paper_setting_words({"temperature": None, "x_y": 2}, rec) == "no temperature $T$, x_y = 2"
    rec.protocol["labels"]["load"] = "Load (nominal)"  # a remark, not a unit
    assert pv._paper_setting_words({"load": 5}, rec) == "load (nominal) = 5"
    assert pv._same_places("70.00", "at least 65.00") == ("70", "at least 65")
    assert pv._same_places("70.00", "at least 64.50") == ("70.0", "at least 64.5")
    assert pv._same_places("7000", "at least 65.00") == ("7000", "at least 65.00")


def test_a_reader_meets_the_unit_beside_the_number() -> None:
    def seen(text: str, after: str, key: str = "width_nm @ speed=all") -> str:
        return pv.without_marks("It reaches <!-- fi:v {{v:" + key + "}} -->" + text + "<!-- /fi:v -->" + after)

    assert seen("70 (the largest of 14, at speed = 5)", " nm for A.") == "It reaches 70 nm (the largest of 14, at speed = 5) for A."
    assert seen("70", " nm for A.") == "It reaches 70 nm for A."
    assert seen("70 (the largest of 14)", " at speed 5.") == "It reaches 70 (the largest of 14) at speed 5."
    assert seen("70 (the largest of 14)", " nm/s.") == "It reaches 70 (the largest of 14) nm/s."
    assert seen("70 (of 14)", " nm, 5 mm", "width_mm") == "It reaches 70 (of 14) nm, 5 mm"


def test_a_point_given_by_a_candidate_elsewhere_too_names_no_place() -> None:
    # equal at the four significant figures printed: no place is named
    cells = [{"cell": {"temperature": t}, "key": f"temperature={t}",
              "metrics": {"peak_yield": {"values": [1.0], "trials": [0]}, "peak_yield_error": {"values": [1e-7], "trials": [0]}}}
             for t in (300, 350)]
    spec = {"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}
    rec = pv.from_cells(cells, {"grid": {"temperature": [300, 350]}, "metrics": [spec]})
    got = pv.resolve("{{v:peak_yield @ temperature=all}}", rec)
    assert got.text == ("at least 0.9999 (the largest of 2 candidates judged together over the settings; both candidates give "
                        "1.000 to four significant figures; both candidates are not shown to fall below 0.9999)"), got.text


def test_two_methods_equal_at_four_significant_figures_name_no_method() -> None:
    # two methods, four runs each, equal at the four significant figures the value is printed at: naming one method for a
    # number the other gives too would mislead (printing the point at more digits than its bound reads as a point below
    # it: "at least 0.4660 ... 0.465991"), so no method is named
    cells = [{"cell": {"method": m}, "key": f"method={m}",
              "metrics": {"peak_yield": {"values": [v] * 4, "trials": [0, 1, 2, 3]},
                          "peak_yield_error": {"values": [2e-6] * 4, "trials": [0, 1, 2, 3]}}}
             for m, v in (("A", 1.00042), ("B", 1.00038))]
    spec = {"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}
    rec = pv.from_cells(cells, {"grid": {"method": ["A", "B"]}, "metrics": [spec]})
    got = pv.resolve("{{v:peak_yield @ method=all}}", rec)
    assert got.text.endswith("; all 8 candidates give 1.000 to four significant figures; 4 of the 8 candidates are not "
                             "shown to fall below 1.000)"), got.text
    assert pv.resolve("{{v:peak_yield @ method=each | max}}", rec).text == got.text


def test_the_point_says_its_own_design_and_the_words_after_it_speak_of_the_other_candidates() -> None:
    def best(**kw: object) -> dict:
        return {"at": "best", "alternative": {"material": "B"}, "results": ["peak_yield"], **kw}

    start = {"at": "start", "why": "the pass did not run", "results": ["peak_yield"]}
    design = {(300, "A"): start, (300, "B"): best(), (350, "A"): start, (350, "B"): start}
    key = "{{v:peak_yield @ temperature=all, material=all}}"
    got = pv.resolve(key, _materials_records(design=design))
    # the point ran at the best design found, the others at the starting design: each is said for what it is
    assert got.text == ("at least 0.5910 (the largest of 4 candidates judged together over the settings; from the candidate "
                        "at temperature = 300, material = B (the best design found), which gives 0.6000; 2 of the 4 "
                        "candidates are not shown to fall below 0.5910), some candidates at the starting design"), got.text
    reported = pv.resolve(key, _materials_records(design={**design, (300, "B"): best(check_kept=True)}))
    assert "material = B (the design reported), which gives 0.6000" in reported.text, reported.text
    # every candidate at the starting design: the point says so, and so do the words after the value
    every = pv.resolve(key, _materials_records(design={k: start for k in design}))
    assert every.text.endswith("material = B (the starting design), which gives 0.6000; 2 of the 4 candidates are not "
                               "shown to fall below 0.5910), at the starting design"), every.text
    # a result the search does not watch: no design is said
    other = {k: {**v, "results": ["another_result"]} for k, v in design.items()}
    plain = pv.resolve(key, _materials_records(design=other))
    assert plain.text == pv.resolve(key, _materials_records()).text, plain.text
    # a printed tie names no candidate, so the words after the value stay as they were
    assert pv.resolve("{{v:peak_yield @ temperature=300, material=A}}", _materials_records(design=design)).text == (
        "0.5000 (95% CI 0.4922 to 0.5078), at the starting design")


def test_the_point_is_printed_alike_by_every_reader() -> None:
    from core import extremes
    from core import trial_table

    for x in (0.6, 1.0, 1.00042, -0.48213, 7.70412, 123456.7, 0.000123456, 1e-7, 0.99996, 59.1034):
        for digits in (4, 5, 6):
            assert extremes._sig(x, digits) == pv.sig(x, digits), (x, digits)
    one = _materials_records().extremes()["peak_yield"]["groups"]["temperature=300"]
    said = "from the candidate at material = B, which gives 0.6000"
    assert said in extremes.says(one) and said in trial_table.how_words(one)
    assert said in pv.resolve("{{v:peak_yield @ temperature=300, material=all}}", _materials_records()).text


def test_undeclared_keys_keep_their_values_beside_a_declared_largest() -> None:
    rec = _top_records()
    # the error returned beside it is not a declared extreme: its mean, as before
    assert pv.resolve("{{v:peak_yield_error @ temperature=300}}", rec).text == "0.01000"
    plain = pv.from_cells(rec.cells, {"grid": {"temperature": [300, 350]}})
    assert pv.resolve("{{v:peak_yield @ temperature=300}}", plain).text.startswith("1.5")
    assert pv.resolve("{{v:peak_yield @ temperature=each | max}}", plain).text.startswith("3.5")


# --- a declared largest inside math, and the words beside a split pick ------------------------------------------------

_SPLIT_NOTE = ("(the candidate picked on a separate sample, one of 2 candidates; higher, among the designs found: 5.600 at "
               "temperature = 300, run 1)")
#: The same in the paper's text: how it was picked is said once, and the supplement says it of each value.
_SPLIT_BRIEF = "(higher, among the designs found: 5.600 at temperature = 300, run 1)"


def _split_settings(n: int) -> pv.Records:
    # At every setting the pick (run 0) is 5.00 +- 0.05 and run 1's design is confirmed above it at 5.60.
    temps = [300 + 10 * i for i in range(n)]
    cells = [{"cell": {"temperature": t}, "key": f"temperature={t}",
              "metrics": {"peak_yield": {"values": [5.00, 5.60], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.05, 0.01], "trials": [0, 1]},
                          "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]},
                          "pick_value": {"values": [6.0, 5.5], "trials": [0, 1]}}} for t in temps]
    spec = {"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_value"}
    return pv.from_cells(cells, {"grid": {"temperature": temps}, "metrics": [spec]})


def test_the_split_note_is_in_parentheses_so_the_next_clause_cannot_attach_to_the_last_design_named() -> None:
    got = pv.resolve("{{v:peak_yield @ temperature=300}}", _split_records(5.60))
    assert got.text == "5.000 (95% CI 4.902 to 5.098) " + _SPLIT_NOTE, got.text


def _math_checks(tmp_path: Path, md: str, rec: pv.Records) -> str:
    """The rendered paper, after checking that the next render, the mark check and the typed-number check all keep it."""
    from core import paper_facts as pf
    out = pf.render(md, tmp_path, records=rec).text
    assert pf.render(out, tmp_path, records=rec).text == out, "the next render gives the same paper"
    assert pf.to_placeholders(out) == md, "the keys come back exactly as written"
    check = pv.verify_marks(out, rec)
    assert check.repaired == [] and check.unverified == [], (check.repaired, check.unverified)
    assert pf.untraced_typed(out, None, "") == [], "FI's own words after the math are not typed numbers"
    return pv.without_marks(out)


def test_a_split_pick_inside_math_keeps_the_number_typeset_and_its_words_follow_the_math(tmp_path: Path) -> None:
    text = _math_checks(tmp_path, "The largest yield is $y_{max} = {{v:peak_yield @ temperature=300}}$ here.",
                        _split_records(5.60))
    assert text == ("The largest yield is $y_{max} = 5.000$ (95% CI 4.902 to 5.098) " + _SPLIT_BRIEF + " here."), text
    # display math: the words follow the closing delimiters, never inside them
    shown = _math_checks(tmp_path, "The largest yield is\n\n$$y_{max} = {{v:peak_yield @ temperature=300}}$$\n",
                         _split_records(5.60))
    assert "$$y_{max} = 5.000$$ (95% CI 4.902 to 5.098) " + _SPLIT_BRIEF in shown, shown


def test_an_at_least_value_is_printed_alone_and_how_it_was_judged_goes_to_the_supplement(tmp_path: Path) -> None:
    """The words after it, forty of them in an abstract, made the text unreadable: the paper says once what "at least"
    means, and the supplement says of each value how it was judged."""
    rec = _top_records()
    text = _math_checks(tmp_path, "So $y = {{v:peak_yield @ temperature=300}}$.", rec)
    assert text.startswith("So $y = at least 1.98") and text.endswith("$."), text
    paper = "The yield is {{v:peak_yield @ temperature=300}} here, and {{v:peak_yield @ temperature=300}} again."
    text = _math_checks(tmp_path, paper, rec)
    assert "candidates" not in text and text.count("at least 1.98") == 2, text
    listed = pv.bounds_list(pv.fill_values(paper, rec)[0], rec)
    assert listed.count("\n") == 0 and listed.startswith("- ") and "at temperature = 300: at least 1.98" in listed, listed
    assert listed.endswith("(the largest of 2 candidates judged together)."), listed
    assert pv.bounds_sentence(rec) == ('A value given as "at least" is a one-sided 95% bound on the largest of several '
                                       "candidates judged together; the supplement says for each how many there were and "
                                       "which one gave it.")


def test_how_a_value_was_picked_is_said_once_and_for_each_in_the_supplement() -> None:
    rec = _split_records(5.60)
    text = pv.fill_values("The yield is {{v:peak_yield @ temperature=300}}.", rec)[0]
    assert _SPLIT_BRIEF in text and "picked" not in text, "a higher design found is a result: it stays beside the value"
    assert _SPLIT_NOTE in pv.bounds_list(text, rec)
    assert pv.bounds_sentence(rec) == (
        "Where a value is the largest of several candidates, the candidate was picked on one sample and its value measured "
        "on another; the supplement says for each how many there were.")
    one = _picked(designs=(3.0, 3.0, 3.0, 3.0))  # known negative: one candidate, nothing picked, no bound
    text = pv.fill_values("The yield is {{v:peak_yield @ temperature=300}}.", one)[0]
    assert pv.bounds_list(text, one) == "" and pv.bounds_sentence(one) == "" and pv.bounds_sentence(None) == ""


def test_two_declared_largest_keys_in_one_math_span_each_say_their_words_by_their_value(tmp_path: Path) -> None:
    rec = _split_settings(2)
    text = _math_checks(tmp_path, "Here $a = {{v:peak_yield @ temperature=300}}, b = {{v:peak_yield @ temperature=310}}$.",
                        rec)
    math, _, after = text.partition("$ ")
    assert math == "Here $a = 5.000, b = 5.000", text
    first, second = after.index("temperature = 300, run 1"), after.index("temperature = 310, run 1")
    assert first < second and after.count("95% CI 4.902 to 5.098") == 2, text


def test_a_declared_largest_beside_a_plain_key_in_one_math_span_names_its_value_so_its_interval_is_not_the_whole_expressions(
        tmp_path: Path) -> None:
    cells = [{"cell": {"temperature": 300}, "key": "temperature=300",
              "metrics": {"peak_yield": {"values": [5.00, 5.60], "trials": [0, 1]},
                          "peak_yield_error": {"values": [0.05, 0.01], "trials": [0, 1]},
                          "pick_value": {"values": [6.0, 5.5], "trials": [0, 1]},
                          "loss": {"values": [1.0, 1.4], "trials": [0, 1]}}}]
    spec = {"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_value"}
    rec = pv.from_cells(cells, {"grid": {"temperature": [300]},
                                "metrics": [spec, {"id": "loss", "kind": "mean", "estimand": "e", "unit": "u"}]})
    text = _math_checks(tmp_path, "Then $d = {{v:peak_yield @ temperature=300}} - {{v:loss @ temperature=300}}$ here.", rec)
    math, _, after = text.partition("$ ")
    assert math == "Then $d = 5.000 - 1.200", text
    assert after.startswith("(5.000 (95% CI 4.902 to 5.098)"), "the interval names the value it belongs to: " + text


def test_a_range_of_a_split_pick_names_the_higher_designs_once_and_capped_and_inside_math_only_a_to_b(tmp_path: Path) -> None:
    from core import extremes
    rec = _split_settings(8)
    spread = pv.resolve("{{v:peak_yield @ temperature=each | range}}", rec)
    assert spread.text.count("higher, among the designs found") == 1, spread.text
    assert spread.text.count(" at temperature = ") == extremes.HIGHER_NAMED, spread.text
    assert spread.text.endswith(f", and {8 - extremes.HIGHER_NAMED} more)"), spread.text
    assert spread.bare == "5.000 to 5.000", spread.bare
    text = _math_checks(tmp_path, "The range is $r = {{v:peak_yield @ temperature=each | range}}$.", rec)
    assert text.startswith("The range is $r = 5.000 to 5.000$ (in each setting, the candidate picked on a separate sample; "
                           "higher, among the designs found: 5.600 at temperature = 300"), text
    assert text.count("higher, among the designs found") == 1, text


# --- a split pick of several candidates says it is one picked candidate, and the sheet calls FI's value no mean ----------

_PICKED = "the candidate picked on a separate sample, one of 4 candidates"


def _picked(picks=(0.2, 0.4, 0.9, 0.3), designs=(3.0, 4.0, 5.0, 6.0), values=(0.9990, 1.0000, 1.0011, 0.9998),
            errors=None, settings=(300,), kind="largest") -> pv.Records:
    # Four runs at each temperature, each at its own design (``designs`` None: no design record); the run with the largest
    # selection value is picked and measured again on its own sample. With the defaults run 2 (1.0011) is picked, and the
    # four runs' mean (1.0000) is the value of no design.
    n = len(values)
    trials = list(range(n))
    cells = []
    for t in settings:
        metrics = {"peak_yield": {"values": list(values), "trials": trials},
                   "peak_yield_error": {"values": list(errors or [0.0006] * n), "trials": trials},
                   "pick_value": {"values": list(picks), "trials": trials}}
        if designs is not None:
            metrics["peak_yield_design_steps"] = {"values": list(designs), "trials": trials}
        cells.append({"cell": {"temperature": t}, "key": f"temperature={t}", "metrics": metrics})
    spec = {"id": "peak_yield", "kind": kind, "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_value"}
    return pv.from_cells(cells, {"grid": {"temperature": list(settings)}, "metrics": [spec]})


def test_a_split_pick_of_several_candidates_says_it_is_one_picked_candidate() -> None:
    rec = _picked()
    for form in ("", ":mean", ":mean_ci"):
        got = pv.resolve("{{v:peak_yield" + form + " @ temperature=300}}", rec)
        assert got.text == f"1.0011 (95% CI 0.9999 to 1.0023) ({_PICKED})", (form, got.text)
        assert got.numbers == [1.0011, pytest.approx(1.0011 - 1.959964 * 0.0006), pytest.approx(1.0011 + 1.959964 * 0.0006)]
        assert got.inputs["note"] == f"({_PICKED})", got.inputs
    for form in (":ci", ":pm"):
        got = pv.resolve("{{v:peak_yield" + form + " @ temperature=300}}", rec)
        assert got.text == f"0.9999 to 1.0023 ({_PICKED})", (form, got.text)
        assert got.numbers[0] == 1.0011


def test_a_split_pick_inside_math_keeps_its_words_after_the_math(tmp_path: Path) -> None:
    got = pv.resolve("{{v:peak_yield:mean_ci @ temperature=300}}", _picked())
    assert got.bare == "1.0011" and got.after == f" (95% CI 0.9999 to 1.0023) ({_PICKED})", (got.bare, got.after)
    # the count in FI's words is no typed number, and the next render keeps the paper as it is
    text = _math_checks(tmp_path, "The peak is $y = {{v:peak_yield @ temperature=300}}$ here.", _picked())
    assert text == f"The peak is $y = 1.0011$ (95% CI 0.9999 to 1.0023) here.", text


def test_a_split_of_one_candidate_is_unchanged() -> None:
    # every run at one design: one candidate measured four times, its runs pooled; nothing was picked from several
    got = pv.resolve("{{v:peak_yield:mean_ci @ temperature=300}}", _picked(designs=(3.0, 3.0, 3.0, 3.0)))
    assert got.text == "0.99998 (95% CI 0.99939 to 1.00056)", got.text


def test_a_split_pick_whose_candidate_pools_two_runs_of_one_design_says_one_of_2_candidates() -> None:
    # two designs, each run twice: the picked candidate's value is the mean of its own two runs, still one of 2 candidates
    got = pv.resolve("{{v:peak_yield:mean_ci @ temperature=300}}",
                     _picked(picks=(1, 1, 3, 3), designs=(1.0, 1.0, 2.0, 2.0), values=(0.41, 0.43, 0.45, 0.47),
                             errors=[0.01] * 4))
    assert got.text == ("0.460 (95% CI 0.446 to 0.474) (the candidate picked on a separate sample, one of 2 "
                        "candidates)"), got.text


def test_a_split_pick_says_the_candidates_that_returned_no_selection_value() -> None:
    got = pv.resolve("{{v:peak_yield:mean_ci @ temperature=300}}", _picked(picks=(0.2, 0.4, 0.9, None)))
    assert got.text == (f"1.0011 (95% CI 0.9999 to 1.0023) ({_PICKED}; 1 of the 4 judged candidates returned no selection "
                        "value)"), got.text
    only = pv.resolve("{{v:peak_yield:mean_ci @ temperature=300}}", _picked(picks=(None, None, 0.9, None)))
    assert only.text == (f"1.0011 (95% CI 0.9999 to 1.0023) ({_PICKED}; 3 of the 4 judged candidates returned no selection "
                         "value)"), only.text


def test_a_split_pick_of_runs_with_no_design_record_says_candidate() -> None:
    got = pv.resolve("{{v:peak_yield:mean_ci @ temperature=300}}", _picked(designs=None))
    assert got.text == f"1.0011 (95% CI 0.9999 to 1.0023) ({_PICKED})", got.text
    assert "design" not in got.text


def test_a_split_pick_with_a_higher_design_keeps_the_higher_list_after_the_new_words() -> None:
    got = pv.resolve("{{v:peak_yield @ temperature=300}}", _picked(picks=(9.0, 1.0, 1.0, 1.0), values=(1.0, 1.0, 1.0, 1.2),
                                                                   errors=[0.001] * 4))
    assert got.text == (f"1.0000 (95% CI 0.9980 to 1.0020) ({_PICKED}; higher, among the designs found: 1.200 at the one "
                        "setting, run 3)"), got.text


def test_a_range_over_split_picks_says_each_is_a_picked_candidate() -> None:
    rec = _picked(picks=(1, 3, 2, 0), values=(0.41, 0.45, 0.43, 0.44), errors=[0.01] * 4, settings=(300, 350))
    got = pv.resolve("{{v:peak_yield @ temperature=each | range}}", rec)
    assert got.text == "0.4500 to 0.4500 (in each setting, the candidate picked on a separate sample)", got.text
    assert got.numbers == [0.45, 0.45]
    # one setting of one candidate: only the other is a pick from several
    cells = [dict(c, metrics=dict(c["metrics"])) for c in rec.cells]
    cells[1]["metrics"]["peak_yield_design_steps"] = {"values": [3.0] * 4, "trials": [0, 1, 2, 3]}
    mixed = pv.from_cells(cells, rec.protocol)
    got = pv.resolve("{{v:peak_yield @ temperature=each | range}}", mixed)
    assert got.text.endswith(" (in 1 of the 2 settings, the candidate picked on a separate sample)"), got.text


def test_a_range_over_bounds_is_unchanged() -> None:
    spread = pv.resolve("{{v:peak_yield @ temperature=each | range}}", _top_records())
    assert spread.text == "1.980 to 3.980 (at least, in each setting)", spread.text


def test_a_range_over_a_picked_setting_and_a_bound_setting_counts_each_kind_on_its_own() -> None:
    # at 300 every run returns a selection value, so its value is a picked candidate's own (one of 4); at 350 none does, so
    # its value is "at least" a bound. The bound words name only the setting that is a bound.
    rec = _picked(picks=(1, 3, 2, 0), values=(0.41, 0.45, 0.43, 0.44), errors=[0.01] * 4, settings=(300, 350))
    cells = [dict(c, metrics=dict(c["metrics"])) for c in rec.cells]
    cells[1]["metrics"]["peak_yield"] = {"values": [0.40, 0.42, 0.46, 0.44], "trials": [0, 1, 2, 3]}
    del cells[1]["metrics"]["pick_value"]
    mixed = pv.from_cells(cells, rec.protocol)
    assert pv.resolve("{{v:peak_yield @ temperature=350}}", mixed).text.startswith("at least 0.4375 "), \
        pv.resolve("{{v:peak_yield @ temperature=350}}", mixed).text
    got = pv.resolve("{{v:peak_yield @ temperature=each | range}}", mixed)
    assert got.text == ("0.4375 to 0.4500 (at least, in 1 of the 2 settings; in 1 of the 2 settings, the candidate picked "
                        "on a separate sample)"), got.text
    assert "in each setting" not in got.text
    # a setting of one candidate is neither a bound nor a pick from several: only the bound setting is counted
    cells[0]["metrics"]["peak_yield_design_steps"] = {"values": [3.0] * 4, "trials": [0, 1, 2, 3]}
    one = pv.resolve("{{v:peak_yield @ temperature=each | range}}", pv.from_cells(cells, rec.protocol))
    assert one.text.endswith(" (at least, in 1 of the 2 settings)"), one.text


def test_a_split_pick_beside_unjudged_candidates_counts_both_on_one_basis() -> None:
    # two of the four runs have no recorded error, so two candidates are judged: the pick is one of the 2 judged ones, and
    # the 2 left out are counted of all 4, so the two totals never read as the same group
    got = pv.resolve("{{v:peak_yield @ temperature=300}}",
                     _picked(picks=(1, 3, 2, 0), values=(0.41, 0.45, 0.43, 0.44), errors=[0.01, 0.01, 0.0, 0.0]))
    assert got.text == ("0.450 (95% CI 0.430 to 0.470) (the candidate picked on a separate sample, one of 2 judged "
                        "candidates; 2 of 4 candidates had no recorded error above 0 and were not judged)"), got.text


def _two_temperatures(kind: str = "largest") -> pv.Records:
    # At 300 the pick (run 0) prints 1.000 while run 1's design is confirmed higher (1.6), so the trials' mean is 1.3; at 350
    # both runs give 1.2. By the trials' mean 300 is the highest line; by the value FI prints, 350 is. ``loss`` beside it is
    # a plain result.
    cells = []
    for t, a, b in ((300, 1.0, 1.6), (350, 1.2, 1.2)):
        cells.append({"cell": {"temperature": t}, "key": f"temperature={t}",
                      "metrics": {"peak_yield": {"values": [a, b], "trials": [0, 1]},
                                  "peak_yield_error": {"values": [0.01, 0.01], "trials": [0, 1]},
                                  "peak_yield_design_steps": {"values": [3.0, 7.0], "trials": [0, 1]},
                                  "pick_value": {"values": [9.0, 1.0], "trials": [0, 1]},
                                  "loss": {"values": [t / 100, t / 100 + 0.2], "trials": [0, 1]}}})
    spec = {"id": "peak_yield", "kind": kind, "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_value"}
    return pv.from_cells(cells, {"grid": {"temperature": [300, 350]},
                                 "metrics": [spec, {"id": "loss", "kind": "mean", "estimand": "e", "unit": "u"}]})


_EXTREME_HEADING = ("peak_yield: lowest and highest of FI's value of this declared {kind} (each line is one candidate's own "
                    "value or a bound over several candidates, not an average of them)")


def _after(sheet: str, heading: str) -> list[str]:
    lines = sheet.splitlines()
    i = lines.index(heading)
    return lines[i + 1:i + 3]


def test_the_sheet_heads_a_declared_largest_by_fis_value_and_ranks_by_it() -> None:
    sheet = pv.sheet(_two_temperatures(), max_lines=1)  # forced to the lowest-and-highest fallback
    heading = _EXTREME_HEADING.format(kind="largest")
    assert heading in sheet.splitlines() and "mean" not in heading, sheet
    assert "peak_yield: lowest and highest mean" not in sheet
    lowest, highest = _after(sheet, heading)
    assert "temperature=300}} -> 1.000 (95% CI" in lowest, lowest
    assert "temperature=350}} -> 1.200 (95% CI" in highest, highest
    smallest = pv.sheet(_two_temperatures("smallest"), max_lines=1)
    assert _EXTREME_HEADING.format(kind="smallest") in smallest.splitlines(), smallest
    # the capped list says its lines are each quantity's lowest and highest line, as its heading says, and calls none a mean
    capped = pv.sheet(_two_temperatures(), max_lines=1, max_shown=4)
    assert ("Too many settings to list; the lowest and highest line of each quantity (as its heading says; the plan's "
            "first), then pooled lines, as many as fit (any other key can still be placed):") in capped, capped


def test_the_sheet_offers_a_formless_key_for_a_declared_extreme() -> None:
    rec = _two_temperatures()
    sheet = pv.sheet(rec)
    assert "peak_yield:mean_ci" not in sheet and "peak_yield:mean " not in sheet, sheet
    line = next(ln for ln in sheet.splitlines() if ln.startswith("- {{v:peak_yield @ temperature=350}} -> "))
    formless = pv.resolve("{{v:peak_yield @ temperature=350}}", rec)
    assert formless.text == pv.resolve("{{v:peak_yield:mean_ci @ temperature=350}}", rec).text
    assert line == "- {{v:peak_yield @ temperature=350}} -> " + formless.text, line
    assert "{{v:peak_yield @ temperature=all}}" in sheet, sheet


def test_the_sheet_of_a_plain_result_keeps_its_mean_heading_and_mean_ci_key() -> None:
    rec = _two_temperatures()
    sheet = pv.sheet(rec, max_lines=1)
    lowest, highest = _after(sheet, "loss: lowest and highest mean")
    assert lowest.startswith("- {{v:loss:mean_ci @ temperature=300}} -> "), lowest
    assert highest.startswith("- {{v:loss:mean_ci @ temperature=350}} -> "), highest
    assert "{{v:loss:mean_ci @ temperature=all}}" in pv.sheet(rec)


# --- a mean over several settings says so, also with an interval ---------------------------------------------------------

def _dose_cells(per_dose: dict[float, list[float]], unread: dict[str, list[str]] | None = None) -> list[dict]:
    """A decay rate measured at a few doses, several trials each; ``unread`` adds an axis nothing reads (copies)."""
    out = []
    extra = unread or {"": [""]}
    for dose, values in per_dose.items():
        for axis, names in extra.items():
            for name in names:
                cell = {"dose": dose, **({axis: name} if axis else {})}
                out.append({"cell": cell, "key": ",".join(f"{k}={v}" for k, v in cell.items()), "planned": len(values),
                            "ok": len(values), "failed": 0, "metrics": {"rate": {"values": list(values)}}})
    return out


_TWO_DOSES = {1.0: [0.50, 0.52, 0.48, 0.51], 2.0: [0.53, 0.55, 0.51, 0.54]}  # overlapping: the pooled mean fills


def test_a_mean_over_several_settings_says_so_also_with_an_interval():
    rec = pv.from_cells(_dose_cells(_TWO_DOSES))
    plain = pv.resolve("rate @ dose=all", rec)
    assert plain.filled and plain.text == "0.5175 (mean over 2 settings)", plain.text
    ci = pv.resolve("rate:mean_ci @ dose=all", rec)
    assert ci.filled and ci.text.startswith("0.517 (mean over 2 settings; 95% CI "), ci.text
    assert ci.text.endswith("; 8 trials)"), ci.text
    # the number alone (inside math), the interval's ends and the +/- form are unchanged
    assert ci.bare == "0.517" and plain.bare == "0.5175"
    assert "mean over" not in pv.resolve("rate:ci @ dose=all", rec).text
    assert "mean over" not in pv.resolve("rate:pm @ dose=all", rec).text


def test_a_mean_at_one_setting_gains_no_words():
    rec = pv.from_cells(_dose_cells(_TWO_DOSES))
    assert pv.resolve("rate @ dose=1", rec).text == "0.5025"
    assert "mean over" not in pv.resolve("rate:mean_ci @ dose=1", rec).text


def test_settings_that_all_give_one_value_gain_no_words():
    # the trials differ, the settings' means are one value at the places printed: it is that value, not a mean of several
    rec = pv.from_cells(_dose_cells({1.0: [0.50, 0.52], 2.0: [0.52, 0.50]}))
    assert pv.resolve("rate @ dose=all", rec).text == "0.5100"
    assert "mean over" not in pv.resolve("rate:mean_ci @ dose=all", rec).text


def test_copies_under_an_unread_axis_count_once():
    cells = _dose_cells(_TWO_DOSES, unread={"label": ["a", "b"]})
    rec = pv.from_cells(cells, unread=["label"])
    assert pv.resolve("rate @ dose=all", rec).text == "0.5175 (mean over 2 settings)"


# --- the setting a topic's quantity is asked at gives one key -------------------------------------------------------------

def test_filling_key_with_at_gives_one_key_or_none():
    rec = pv.from_cells(_dose_cells({**_TWO_DOSES, 3.0: [0.90, 0.92, 0.88, 0.91]}))
    # no setting asked: as before (the mean over every dose is refused here, it changes with dose; the first dose fills)
    assert rec.filling_key("rate").key == "rate @ dose=1"
    assert pv.from_cells(_dose_cells(_TWO_DOSES)).filling_key("rate").key == "rate @ dose=all"
    at_two = rec.filling_key("rate", {"dose": 2})
    assert at_two is not None and at_two.key == "rate @ dose=2" and at_two.text == "0.5325"
    assert rec.filling_key("rate", {"dose": "2.0"}).key == "rate @ dose=2"  # a value as text is the same setting
    # a setting the record does not have, or an axis it does not have: no key, never the mean over every setting
    assert rec.filling_key("rate", {"dose": 7}) is None
    assert rec.filling_key("rate", {"temperature": 2}) is None


def test_filling_key_at_a_setting_with_no_number_is_none_not_another_setting():
    cells = _dose_cells(_TWO_DOSES) + _dose_cells({3.0: [float("nan"), float("nan")]})
    rec = pv.from_cells(cells)
    assert rec.filling_key("rate", {"dose": 3}) is None
    assert rec.filling_key("rate", {"dose": 1}).text == "0.5025"


def _dose_temp_cells() -> list[dict]:
    """A rate measured at two doses and two temperatures: it changes strongly with temperature, little with dose."""
    spec = {(1, 10): [1.0, 1.01, 0.99, 1.0], (1, 20): [5.0, 5.01, 4.99, 5.0],
            (2, 10): [1.1, 1.11, 1.09, 1.1], (2, 20): [5.1, 5.11, 5.09, 5.1]}
    return [{"cell": {"dose": d, "temp": t}, "key": f"dose={d},temp={t}", "planned": len(v), "ok": len(v), "failed": 0,
             "metrics": {"rate": {"values": list(v)}}} for (d, t), v in spec.items()]


def test_a_setting_asked_when_the_result_changes_along_another_axis_gives_that_reason():
    """`at` names dose only, the rate changes with temperature: no key fills, and the reason is the key's own (the
    temperature), not that the record lacks the dose. The record holds 8 trials at dose 2."""
    rec = pv.from_cells(_dose_temp_cells())
    assert rec.filling_key("rate", {"dose": 2}) is None
    got = rec.asked_value("rate", {"dose": 2})
    assert not got.filled and "changes with temp" in got.hit.reason, got.hit
    # a setting the record does not have says so, also through the same call
    missing = rec.asked_value("rate", {"dose": 7})
    assert not missing.filled and "dose=7 is not a setting of the record" in missing.hit.reason, missing.hit
    assert "temperature is not" in rec.asked_value("rate", {"temperature": 10}).hit.reason
    # naming both axes fills
    assert rec.asked_value("rate", {"dose": 2, "temp": 20}).filled


def test_a_setting_asked_as_text_names_the_records_number():
    rec = pv.from_cells(_dose_cells(_TWO_DOSES))  # the record holds dose 2.0
    got = rec.filling_key("rate", {"dose": "2"})
    assert got is not None and got.key == "rate @ dose=2" and got.text == "0.5325", got
    assert rec.filling_key("rate", {"dose": 2}).key == got.key  # the same key as the number itself


def test_what_answers_a_quantity_asked_at_no_setting():
    assert [k.key for k in pv.from_cells(_dose_cells(_TWO_DOSES)).answer_keys("rate")] == ["rate @ dose=all"]
    three = pv.from_cells(_dose_cells({**_TWO_DOSES, 3.0: [0.90, 0.92, 0.88, 0.91]}))  # the rate changes with dose
    assert [k.key for k in three.answer_keys("rate")] == ["rate @ dose=1", "rate @ dose=2", "rate @ dose=3"]
    assert [k.key for k in three.answer_keys("rate", {"dose": 2})] == ["rate @ dose=2"]
    twelve = pv.from_cells(_dose_cells({float(d): [d, d + 0.02, d - 0.02, d + 0.01] for d in range(1, 13)}))
    assert len(twelve.answer_keys("rate")) == 12

    def crossed(per_dose: float) -> pv.Records:
        return pv.from_cells([{"cell": {"dose": d, "temp": t}, "key": f"dose={d},temp={t}", "planned": 4, "ok": 4, "failed": 0,
                               "metrics": {"rate": {"values": [per_dose * d + 100 * t + e for e in (0.0, 0.1, -0.1, 0.05)]}}}
                              for d in (1, 2) for t in (1, 2)])

    # with temperature alone: a row at each temperature; along both: no key, never the first setting of the record
    assert [k.key for k in crossed(0.0).answer_keys("rate")] == ["rate @ dose=all, temp=1", "rate @ dose=all, temp=2"]
    assert crossed(10.0).answer_keys("rate") == [] and crossed(10.0).filling_key("rate") is not None


def test_a_value_every_trial_gives_alike_has_no_interval_of_no_width():
    """A threshold read off a grid inside the run: 0.3 in every trial was printed "0.300000 (95% CI 0.300000 to 0.300000)"."""
    rec = pv.from_cells(_dose_cells({1.0: [0.3] * 5, 2.0: [0.3, 0.31, 0.29, 0.3, 0.3]}))
    for form in ("mean_ci", "pm"):
        assert pv.resolve("{{v:rate:%s @ dose=1}}" % form, rec).text == "0.3000 (the same in all 5 trials)"
    none = pv.resolve("{{v:rate:ci @ dose=1}}", rec)
    assert not none.filled and "the same in all 5 trials" in none.hit.reason
    assert "95% CI" in pv.resolve("{{v:rate:mean_ci @ dose=2}}", rec).text
    # a real spread far below the mean is still a spread
    narrow = pv.from_cells(_dose_cells({1.0: [1e6, 1e6 + 1e-4, 1e6 - 1e-4, 1e6, 1e6]}))
    assert "the same" not in pv.resolve("{{v:rate:mean_ci @ dose=1}}", narrow).text
    # a comparison still reads the value: against a reference it is above or below, not "no interval"
    plan = {"metrics": [{"id": "rate", "reference": {"value": "rate", "formula": "0.25"}}]}
    above = pv.resolve("{{v:rate:mean @ dose=1 | vs ref}}", pv.from_cells(_dose_cells({1.0: [0.3] * 5, 2.0: [0.2] * 5}), plan))
    assert above.filled and "above" in above.text, above


def test_a_quantity_with_no_one_value_is_said_so_to_the_writer():
    cells = [{"cell": {"dose": d, "temp": t}, "key": f"dose={d},temp={t}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"rate": {"values": [10 * d + 100 * t + e for e in (0.0, 0.1, -0.1, 0.05)]}}} for d in (1, 2) for t in (1, 2)]
    told = pv.asked_lines(pv.from_cells(cells), [{"name": "the rate", "metric": "rate"}])
    assert "so it has no one value" in told and "e.g. {{v:rate @ dose=1, temp=1}}" in told
    assert "no row" not in pv.asked_lines(pv.from_cells(_dose_cells(_TWO_DOSES)), [{"name": "the rate", "metric": "rate"}])


def _spacing_cells(spacings: tuple) -> list[dict]:
    return [{"cell": {"spacing": s}, "key": f"spacing={s}", "planned": 2, "ok": 2, "failed": 0,
             "metrics": {"rate": {"values": [i * 10 + 1.0, i * 10 + 1.2]}}} for i, s in enumerate(spacings)]


def test_a_setting_asked_exactly_is_that_setting_before_one_within_the_tolerance():
    """Settings 3e-16, 7e-16 and 9e-16 all lie within the absolute tolerance a key's value is matched with: a quantity
    asked at 7e-16 (or "9e-16" as text) is the key at the setting asked, never at the first one the tolerance finds."""
    rec = pv.from_cells(_spacing_cells((3e-16, 7e-16, 9e-16)))
    assert rec.asked_value("rate", {"spacing": 7e-16}).key == "rate @ spacing=7e-16"
    assert rec.asked_value("rate", {"spacing": "9e-16"}).key == "rate @ spacing=9e-16"
    assert rec.asked_value("rate", {"spacing": 3e-16}).key == "rate @ spacing=3e-16"


def test_a_setting_whose_value_holds_a_comma_gets_a_true_reason():
    """The record holds the setting "x, y", which no key can name: the reason says the record has it, never that it is
    not a setting, and a list of the record's settings does not read a value with a comma as two."""
    cells = [{"cell": {"mode": m}, "key": f"mode={m}", "planned": 2, "ok": 2, "failed": 0,
              "metrics": {"rate": {"values": [1.0, 1.2]}}} for m in ("x, y", "z")]
    rec = pv.from_cells(cells)
    held = rec.asked_value("rate", {"mode": "x, y"})
    assert not held.filled and "not a setting" not in held.hit.reason, held.hit
    assert "comma" in held.hit.reason, held.hit
    missing = rec.asked_value("rate", {"mode": "w"})
    assert '"x, y", z' in missing.hit.reason, missing.hit
    # a value with a space at its end is held too, and the reason names that, not a comma
    spaced = pv.from_cells([{**cells[1], "cell": {"mode": "z "}, "key": "mode=z "}])
    why = spaced.asked_value("rate", {"mode": "z"}).hit.reason
    assert "not a setting" not in why and "space" in why and "comma" not in why, why


def test_a_refused_mean_keeps_the_writers_instruction_and_a_fact_without_it():
    """The writer is told how to change a refused key; anyone else gets only the fact of why there is no value."""
    rec = pv.from_cells(_dose_temp_cells())
    hit = rec.asked_value("rate", {"dose": 2}).hit
    assert "changes with temp" in hit.reason and "=each" in hit.reason, hit  # the writer's own reason, unchanged
    assert "changes with temp" in hit.fact and "=each" not in hit.fact and "give temp" not in hit.fact, hit.fact
    assert "=each" in hit.text()


# --- a key written in a Markdown table cell escapes its pipe (``\|``); the grammar reads it as the key's own ``|`` ------


def _yield_cells() -> list[dict]:
    """A neutral made-up study: yield_ratio over temperature and batch, three trials a setting, the same from batch to batch
    but for their spread."""
    out = []
    for t, base in ((300, 1.0), (350, 1.4)):
        for b in (1, 2):
            vals = [base + 0.01 * k + (0.005 if b == 2 else 0.0) for k in range(3)]
            out.append({"cell": {"temperature": t, "batch": b}, "key": f"temperature={t},batch={b}", "planned": 3,
                        "ok": 3, "failed": 0, "metrics": {"yield_ratio": {"values": vals}}})
    return out


def test_a_key_in_a_markdown_table_cell_with_an_escaped_pipe_fills_as_the_unescaped_key():
    rec = pv.from_cells(_yield_cells())
    raw = pv.resolve("yield_ratio @ temperature=each, batch=all | max", rec)
    assert raw.filled, raw.hit
    escaped = pv.resolve("yield_ratio @ temperature=each, batch=all \\| max", rec)
    assert escaped.filled, escaped.hit
    assert (escaped.text, escaped.numbers) == (raw.text, raw.numbers)
    table = ("| temperature | largest |\n|---|---|\n"
             "| each | {{v:yield_ratio @ temperature=each, batch=all \\| max}} |\n")
    filled, hits = pv.fill(table, rec)
    assert hits == []
    # the key stays as typed, so the row stays one row in the marker and when it goes back to the writer
    assert "<!-- fi:v {{v:yield_ratio @ temperature=each, batch=all \\| max}} -->" + raw.text in filled
    assert pv.to_placeholders(filled) == table
    assert pv.without_marks(filled).splitlines()[2] == f"| each | {raw.text} |"


def test_an_escaped_pipe_keeps_every_refusal_and_its_reason_names_no_backslash():
    rec = pv.from_cells(_yield_cells())
    typed = pv.resolve("yield_ratio @ temperature=each, batch=all \\| vs 1.5", rec)
    assert not typed.filled and "vs 1.5" in typed.hit.reason and "\\" not in typed.hit.reason, typed.hit
    two = pv.resolve("yield_ratio @ temperature=each, batch=all \\| max \\| min", rec)
    assert not two.filled and "at most one reducer" in two.hit.reason, two.hit
    unknown = pv.resolve("yield_ratio @ temperature=each, batch=all \\| largest", rec)
    assert not unknown.filled and "unknown part 'largest'" in unknown.hit.reason, unknown.hit


def test_a_recorded_answer_and_the_goal_check_read_an_escaped_percent():
    rec = pv.from_cells(_yield_cells())
    from dataclasses import replace

    rec = replace(rec, answers={"yield_gain": 0.25})
    raw = pv.resolve("yield_gain | %", rec)
    escaped = pv.resolve("yield_gain \\| %", rec)
    assert raw.filled and escaped.filled and escaped.text == raw.text, (raw, escaped)
    table = "| gain |\n|---|\n| {{v:yield_gain \\| %}} |\n| {{v:yield_ratio @ temperature=each, batch=all \\| max}} |\n"
    assert pv.placed_metrics(table) == {"yield_gain", "yield_ratio"}


def test_a_range_over_split_picks_says_the_candidates_that_returned_no_selection_value() -> None:
    # at each temperature run 2 returned no selection value: each plain key says "1 of the 4 judged candidates ...", so
    # the range says them too, totalled over its picked settings and on the same judged basis
    rec = _picked(picks=(1, 3, None, 0), values=(0.41, 0.45, 0.43, 0.44), errors=[0.01] * 4, settings=(300, 350))
    assert pv.resolve("{{v:peak_yield @ temperature=300}}", rec).text.endswith(
        "; 1 of the 4 judged candidates returned no selection value)")
    got = pv.resolve("{{v:peak_yield @ temperature=each | range}}", rec)
    assert got.text == ("0.4500 to 0.4500 (in each setting, the candidate picked on a separate sample; 2 of the 8 judged "
                        "candidates returned no selection value)"), got.text
    assert got.numbers == [0.45, 0.45]
    # beside candidates left out for no recorded error: judged ones counted as judged, left-out ones of all, one basis
    left = _picked(picks=(1, 3, None, 0), values=(0.41, 0.45, 0.43, 0.44), errors=[0.01, 0.01, 0.01, 0.0],
                   settings=(300, 350))
    got = pv.resolve("{{v:peak_yield @ temperature=each | range}}", left)
    assert got.text == ("0.4500 to 0.4500 (in each setting, the candidate picked on a separate sample; 2 of the 6 judged "
                        "candidates returned no selection value; 2 of 8 candidates had no recorded error above 0 and were not "
                        "judged)"), got.text
    # a picked setting beside a bound one: the count is of the picked setting's candidates, and says so
    cells = [dict(c, metrics=dict(c["metrics"])) for c in rec.cells]
    cells[1]["metrics"]["peak_yield"] = {"values": [0.40, 0.42, 0.46, 0.44], "trials": [0, 1, 2, 3]}
    del cells[1]["metrics"]["pick_value"]
    got = pv.resolve("{{v:peak_yield @ temperature=each | range}}", pv.from_cells(cells, rec.protocol))
    assert got.text == ("0.4375 to 0.4500 (at least, in 1 of the 2 settings; in 1 of the 2 settings, the candidate picked "
                        "on a separate sample; in that setting, 1 of the 4 judged candidates returned no selection "
                        "value)"), got.text


def test_a_range_over_counted_picks_says_the_candidates_that_returned_no_selection_value() -> None:
    cells = [{"cell": {"size": s}, "key": f"size={s}",
              "metrics": {"over_limit": {"values": [0.0, 1.0, 0.0], "trials": [0, 1, 2]},
                          "over_limit_error": {"values": [2e-17] * 3, "trials": [0, 1, 2]},
                          "pick_score": {"values": [0.9, None, 0.1], "trials": [0, 1, 2]}}}
             for s in (100, 200)]
    spec = {"id": "over_limit", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_score",
            "range": {"min": 0, "max": 1, "physical": True, "unit": "yes/no"}}
    rec = pv.from_cells(cells, {"grid": {"size": [100, 200]}, "metrics": [spec]})
    got = pv.resolve("{{v:over_limit @ size=each | range}}", rec)
    # a count reads no error, so every candidate is counted (never "judged"), as its plain key counts them
    assert got.text.startswith("0 to 0 (in each setting, the candidate picked on `pick_score`; 2 of the 6 candidates "
                               "returned no selection value; higher, "), got.text


# --- a one-sided bound is printed on its own safe side -------------------------------------------------------------------

def _mugs_records() -> pv.Records:
    # The glaze yield of a set of mugs, the largest over four runs at each of two kilns. At kiln 1 no run returns a
    # selection value, so its value is "at least" a bound over its four candidates, whose nearest four figures would
    # claim more than the bound; at kiln 2 every run does, so its value is a picked candidate's own. ``loss`` beside it
    # is a plain result.
    trials = [0, 1, 2, 3]
    cells = []
    for kiln, values, error in ((1, [0.98714, 0.99024, 0.98604, 0.98554], 0.0011), (2, [0.41, 0.45, 0.43, 0.44], 0.01)):
        metrics = {"glaze_yield": {"values": values, "trials": trials},
                   "glaze_yield_error": {"values": [error] * 4, "trials": trials},
                   "glaze_yield_design_steps": {"values": [3.0, 4.0, 5.0, 6.0], "trials": trials},
                   "loss": {"values": [0.2 * kiln, 0.21 * kiln, 0.19 * kiln, 0.2 * kiln + 0.03], "trials": trials}}
        if kiln == 2:
            metrics["pick_value"] = {"values": [1, 3, 2, 0], "trials": trials}
        cells.append({"cell": {"kiln": kiln}, "key": f"kiln={kiln}", "metrics": metrics})
    spec = {"id": "glaze_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u", "select_by": "pick_value"}
    return pv.from_cells(cells, {"grid": {"kiln": [1, 2]},
                                 "metrics": [spec, {"id": "loss", "kind": "mean", "estimand": "e", "unit": "u"}]})


def test_an_at_least_bound_is_printed_never_above_itself_in_every_key_that_prints_it() -> None:
    from core import extremes

    rec = _mugs_records()
    groups = extremes.compute({"cells": rec.cells}, rec.protocol)["glaze_yield"]["groups"]
    bound = groups["kiln=1"]["bound"]
    assert groups["kiln=1"]["how"] == "at_least" and f"{bound:.4g}" == "0.9878" and bound < 0.9878, bound
    plain = pv.resolve("{{v:glaze_yield @ kiln=1}}", rec)
    assert plain.text == "at least 0.9877 (the largest of 4 candidates judged together)", plain.text
    assert plain.numbers == [bound], "the record's own bound is what the reader checks"
    assert pv.resolve("{{v:glaze_yield @ kiln=1 | %}}", rec).text == ("at least 98.77% (the largest of 4 candidates "
                                                                       "judged together)")
    # over both kilns: the head and the not-shown-below tail print the same bound, on its safe side
    over = pv.resolve("{{v:glaze_yield @ kiln=all}}", rec)
    assert over.text == ("at least 0.9874 (the largest of 8 candidates judged together over the settings; from the "
                         "candidate at kiln = 1, which gives 0.9902; 4 of the 8 candidates are not shown to fall below "
                         "0.9874)"), over.text
    assert pv.resolve("{{v:glaze_yield @ kiln=each | max}}", rec).text == over.text
    # the value sheet says the key as the paper prints it
    line = next(ln for ln in pv.sheet(rec).splitlines() if ln.startswith("- {{v:glaze_yield @ kiln=1}} -> "))
    assert line == "- {{v:glaze_yield @ kiln=1}} -> " + plain.text, line


def test_a_range_rounds_only_its_bound_end_outward_and_leaves_points_and_plain_results_alone() -> None:
    rec = _mugs_records()
    # kiln 2's end is a picked candidate's own value (a point), kiln 1's end a bound
    got = pv.resolve("{{v:glaze_yield @ kiln=each | range}}", rec)
    assert got.text == ("0.4500 to 0.9877 (at least, in 1 of the 2 settings; in 1 of the 2 settings, the candidate "
                        "picked on a separate sample)"), got.text
    assert pv.resolve("{{v:glaze_yield @ kiln=each | range | %}}", rec).text.startswith("45.00% to 98.77% ("), \
        pv.resolve("{{v:glaze_yield @ kiln=each | range | %}}", rec).text
    # a split pick and a plain result's interval print as before
    assert pv.resolve("{{v:glaze_yield @ kiln=2}}", rec).text == ("0.450 (95% CI 0.430 to 0.470) (the candidate picked on "
                                                                   "a separate sample, one of 4 candidates)")
    assert pv.resolve("{{v:loss:mean_ci @ kiln=1}}", rec).text == "0.208 (95% CI 0.180 to 0.235; 4 trials)"


def _tied_range(order: tuple[str, ...], third: bool = False) -> pv.Records:
    # The mugs record with kiln 2's picked value set equal to kiln 1's bound, so the two settings tie at a range end; the
    # groups are put in ``order``. ``third`` adds a kiln 3 whose picked value is lower, so the tie is at one end only.
    rec = _mugs_records()
    entry = rec.extremes()["glaze_yield"]
    groups = entry["groups"]
    groups["kiln=2"] = {**groups["kiln=2"], "value": groups["kiln=1"]["bound"]}
    if third:
        groups["kiln=3"] = {**groups["kiln=2"], "value": 0.45, "where": {"kiln": 3}}
    entry["groups"] = {k: groups[k] for k in order}
    return rec


@pytest.mark.parametrize("order", [("kiln=1", "kiln=2"), ("kiln=2", "kiln=1")])
def test_a_range_end_a_bound_and_a_point_tie_at_is_rounded_as_the_bound_in_any_order(order) -> None:
    got = pv.resolve("{{v:glaze_yield @ kiln=each | range}}", _tied_range(order))
    assert got.text.startswith("0.9877 to 0.9877 ("), got.text


@pytest.mark.parametrize("order", [("kiln=1", "kiln=2", "kiln=3"), ("kiln=3", "kiln=2", "kiln=1")])
def test_a_range_tied_at_one_end_rounds_only_that_end_as_the_bound(order) -> None:
    got = pv.resolve("{{v:glaze_yield @ kiln=each | range}}", _tied_range(order, third=True))
    assert got.text.startswith("0.4500 to 0.9877 ("), got.text


def _yes_no_record() -> pv.Records:
    """Two settings of twenty runs: whether each run got there (no word of it in the plan), and the share of the runs in a
    new state, which the analysis worked out from all runs of the setting."""
    def cell(size: int, reached: list[int], share: float) -> dict:
        return {"cell": {"size": size}, "key": f"size={size}", "metrics": {
            "reached": {"values": reached, "trials": list(range(len(reached)))},
            "new_share": {"values": [share], "trials": [0], "derived": True}}}
    return pv.from_cells([cell(1, [1] * 3 + [0] * 17, 1.0), cell(2, [1] * 20, 0.0)], {"metrics": []})


def test_a_yes_no_outcome_the_plan_does_not_name_has_a_shares_interval():
    # the original failure: "0.15 (95% CI -0.02 to 0.32; 20 trials)", a share of runs said to reach below 0
    rec = _yes_no_record()
    assert pv.resolve("{{v:reached:mean_ci @ size=1}}", rec).text == "0.15 (95% Wilson CI 0.05 to 0.36; 20 trials)"


def test_a_value_worked_out_from_all_runs_of_a_setting_has_no_interval_and_no_run_count():
    # the original failure: "1.00 (95% Wilson CI 0.21 to 1.00; 1 trials)" for a share worked out from twenty runs
    rec = _yes_no_record()
    for form in ("", ":mean_ci"):
        got = pv.resolve(f"{{{{v:new_share{form} @ size=1}}}}", rec)
        assert got.filled and got.text == "1.000", got
    for form in ("ci", "pm", "se", "sd"):
        got = pv.resolve(f"{{{{v:new_share:{form} @ size=1}}}}", rec)
        assert not got.filled and "worked out from the setting's runs together" in got.hit.reason, got


def test_one_trial_is_said_in_the_singular():
    m = pv.Measured(1.0, "interval", 0.21, 1.0, "95% Wilson interval", 1)
    assert pv.fmt(m, "mean_ci").endswith("; 1 trial)")


def _own_settings(values: dict, **other) -> dict:
    return {"cell": other, "key": ",".join(f"{k}={v}" for k, v in other.items()), "planned": 2, "ok": 2, "failed": 0,
            "metrics": {k: {"values": v} for k, v in values.items()}}


def test_a_result_run_at_fewer_settings_than_another_can_still_be_placed():
    """One result changes with the dose; a second one was also run at two speeds, a setting the first never had."""
    cells = [_own_settings({"rate": [10.0 * d, 10.0 * d + 1]}, dose=d) for d in (1, 2, 3)]
    cells += [_own_settings({"wear": [d + s, d + s + 0.5]}, dose=d, speed=s) for d in (1, 2) for s in (5, 9)]
    rec = pv.from_cells(cells, None)
    assert rec.fillable() == {"rate", "wear"}
    got = rec.filling_key("rate")
    assert got is not None and got.key == "rate @ dose=1, speed=all" and got.text.startswith("10.5")
    assert "`rate`" in pv.asked_lines(rec, [{"name": "the rate", "metric": "rate"}])


def test_a_result_at_settings_no_key_can_name_is_given_as_its_range():
    cells = [_own_settings({"rate": [float(k), float(k)]}, weights=str([k, 0.5])) for k in (1, 2, 4)]
    rec = pv.from_cells(cells, None)
    got = rec.filling_key("rate")
    assert got is not None and got.filled and sorted(got.numbers)[0] == 1.0 and sorted(got.numbers)[-1] == 4.0


def test_known_positive_a_result_with_no_number_anywhere_still_has_no_key():
    cells = [_own_settings({"rate": [None, float("nan")], "wear": [1.0, 2.0]}, dose=d) for d in (1, 2)]
    rec = pv.from_cells(cells, None)
    assert rec.filling_key("rate") is None and "rate" not in rec.fillable() and "wear" in rec.fillable()


# --- a mean over the trials that gave a value, when some gave none ------------------------------------------------------


def _reaching(values, why=None):
    cell = _own_settings({"limit": values}, dose=1)
    cell["metrics"]["limit"].update({"values": values, "count": len(values), "why_missing": why or {}})
    return pv.from_cells([cell, _own_settings({"limit": [1.0, 2.0]}, dose=2)], None)


def test_a_mean_of_the_trials_that_gave_a_value_says_how_many_did():
    """Before: a threshold 4 of 10 trials reached was printed '3.050 (95% CI ...; 4 trials)', as if four had been run."""
    nan = float("nan")
    rec = _reaching([3.0, 3.2, 2.9, 3.1] + [nan] * 6, {"no crossing up to 5": 6})
    text = pv.resolve("limit:mean_ci @ dose=1", rec).text
    assert text.endswith("; 4 of 10 trials gave a value)") and "; 4 trials" not in text, text
    assert pv.resolve("limit @ dose=1", rec).text == "3.050 (4 of 10 trials gave a value)"
    assert pv.resolve("limit:n @ dose=1", rec).text == "4"
    same = _reaching([3.0] * 4 + [nan] * 6)
    assert "(the same in the 4 of 10 trials that gave a value)" in pv.resolve("limit:mean_ci @ dose=1", same).text
    assert pv.resolve("limit:mean_ci @ dose=2", rec).text.endswith("; 2 trials)")  # every trial gave one: as before


def test_a_trial_that_does_not_measure_a_result_is_not_one_that_gave_none():
    from core import engine_base as eb

    nan = float("nan")
    values = [3.0, 3.2, 2.9, 3.1] + [nan] * 6
    all_reached = _reaching(values, {pv.NOT_MEASURED: 6})
    assert pv.resolve("limit:mean_ci @ dose=1", all_reached).text.endswith("; 4 trials)")
    some = _reaching(values, {"Not measured.": 4, "no crossing up to 5": 2})
    assert pv.resolve("limit:mean_ci @ dose=1", some).text.endswith("; 4 of 6 trials gave a value)")
    assert f'`"{pv.NOT_MEASURED}"`' in eb._SPLIT_PROTOCOL  # the reason FI reads is the one the code writer is told


def test_a_value_of_the_one_setting_where_it_is_defined_counts_no_others():
    """An abstract read "at 104 (2 of 226 settings gave a value)" for an edge that only one place in a scan can have."""
    nan = float("nan")

    def scan(why):
        cells = [_own_settings({"edge": [104.5 if d in (3, 4) else nan]}, dose=d) for d in range(1, 7)]
        for c in cells:
            if c["cell"]["dose"] not in (3, 4) and why:
                c["metrics"]["edge"]["why_missing"] = {why: 1}
        return pv.resolve("edge @ dose=all", pv.from_cells(cells, None)).text
    assert scan("no edge between this dose and the next") == "104.5"
    assert "2 of 6 settings" in scan(""), "a missing value nobody explains is still counted"


def test_a_result_that_is_whole_at_every_setting_is_printed_as_the_tables_print_it():
    """A paper said "5.000 placements were tested" and "10.00 of 145.0" beside a table that says 5, 10 and 145."""
    def text(values, key="tried @ dose=1"):
        return pv.resolve(key, pv.from_cells([_own_settings({"tried": v}, dose=d) for d, v in enumerate(values, 1)], None)).text
    assert text([[5.0], [10.0], [145.0]]) == "5" and text([[5.0], [10.0], [145.0]], "tried @ dose=3") == "145"
    assert text([[5.0], [10.0], [145.5]]) == "5.000", "one value between whole numbers: a measurement"
    assert text([[5.0, 6.0], [10.0, 10.0], [145.0, 145.0]], "tried @ dose=2") == "10.00", "its runs differ: a mean may not be whole"


def test_a_bound_the_writer_already_words_is_not_worded_twice():
    """A real paper read "reaches at least at least 67.62": the writer's words and FI's own."""
    rec = _materials_records("smallest")
    key = "{{v:peak_yield @ temperature=all, material=all}}"
    assert pv.resolve(key, rec).text.startswith("at most 0.4090")
    filled, _values = pv.fill_values(f"The yield is at most {key} here, and {key} there; it is at least {key}.", rec)
    shown = re.sub(r"<!--.*?-->", "", filled)
    assert shown.startswith("The yield is at most 0.4090 here, and at most 0.4090 there")
    assert "at least at most 0.4090" in shown, "words that say another thing are left for the review to see"
    check = pv.verify_marks(filled, rec)
    assert check.checked == 3 and not check.repaired, "a later check reads the same text"


# --- a key that leaves out the settings a quantity has one number over ---------------------------------------------------


def _onset(at: dict[int, float]) -> Any:
    """A study over two mixers and three sizes at two cut-offs compared inside each run; ``onset`` is one number for a mixer,
    kept at the size it was found at and once for each run, ``grade`` is kept for each cut-off."""
    nan, cells = float("nan"), []
    for mixer in ("M1", "M2"):
        for size in (1, 2, 3):
            cell = _own_settings({"onset": [at.get(size, nan)]}, mixer=mixer, size=size)
            cells += [cell] + [_own_settings({"grade": [float(size)]}, mixer=mixer, size=size, cutoff=c) for c in (5, 6)]
    return pv.from_cells(cells, {"grid": {"mixer": ["M1", "M2"], "size": [1, 2, 3]}, "in_each_run": {"cutoff": [5, 6]}})


def test_a_key_that_leaves_out_a_setting_is_filled_when_only_one_number_could_be_meant() -> None:
    rec = _onset({2: 1.7})
    assert pv.resolve("onset @ mixer=M1", rec).text == "1.700 (1 of 3 settings gave a value)"
    # the same key written in full reads the same, and says settings, not trials: each ran once
    assert pv.resolve("onset @ mixer=M1, size=all, cutoff=all", rec).text == "1.700 (1 of 3 settings gave a value)"
    two = pv.resolve("onset @ mixer=M1", _onset({2: 1.7, 3: 2.4}))
    assert not two.filled and "does not name every axis the study varies; missing: size" in two.hit.reason
    assert not pv.resolve("grade @ mixer=M1, size=2", rec).filled  # one number for each cut-off: which one is not said


def _melting(point: dict[tuple[str, int], list[float]]) -> Any:
    """A study over two mixers and three sizes, whose ``point`` is a number at the settings given only (nan elsewhere)."""
    nan = float("nan")
    return pv.from_cells([_own_settings({"point": point.get((m, s), [nan]), "grade": [float(s)]}, mixer=m, size=s)
                          for m in ("M1", "M2") for s in (1, 2, 3)], {"grid": {"mixer": ["M1", "M2"], "size": [1, 2, 3]}})


def test_a_key_with_no_settings_is_filled_when_the_quantity_was_measured_at_one_setting_only() -> None:
    """A paper lost the sentences on a limit measured at one setting: the writer named no setting, and there was no other."""
    rec = _melting({("M1", 2): [0.3141]})
    assert pv.resolve("{{v:point}}", rec).text.startswith("0.3141")
    assert pv.resolve("point @ mixer=M1", rec).text.startswith("0.3141")
    assert not pv.resolve("point @ mixer=M2", rec).filled, "no number there: the one of another setting is not given for it"
    several = pv.resolve("point", _melting({("M1", 2): [1.0, 2.0]})).text
    assert several == "1.500 (2 of 7 trials gave a value)", "it is not read as the value of every setting"


def test_a_key_with_no_settings_is_filled_when_every_setting_gives_the_same_number() -> None:
    same = _melting({(m, s): [6.25] for m in ("M1", "M2") for s in (1, 2, 3)})
    assert pv.resolve("{{v:point}}", same).text.startswith("6.25")
    unlike = _melting({("M1", 1): [2.0, 2.0], ("M1", 2): [2.0, 2.0, 2.0]})
    for form in ("n", "failed"):  # each setting has its own number of trials
        assert not pv.resolve(f"point:{form}", unlike).filled and not pv.resolve(f"point:{form}", _melting({("M1", 2): [0.3141]})).filled


@pytest.mark.parametrize("key", ["{{v:point}}", "{{v:grade}}", "point @ mixer=M1", "grade @ mixer=M2"])
def test_a_key_that_leaves_out_a_setting_is_refused_when_several_numbers_could_be_meant(key: str) -> None:
    got = pv.resolve(key, _melting({("M1", 2): [0.3141], ("M1", 3): [0.2718]}))
    assert not got.filled and "does not name every axis" in got.hit.reason


def test_a_key_with_two_faults_is_refused_with_the_whole_key_that_works() -> None:
    rec = _onset({2: 1.7})
    got = pv.resolve("onset @ mixer=M2, cutoff=5", rec)
    assert not got.filled and "one number for each run, not kept for each value of cutoff" in got.hit.reason
    named = got.hit.reason.partition("{{")[2].partition("}}")[0]
    assert pv.resolve(named, rec).text == "1.700 (1 of 3 settings gave a value)"


# --- a study without randomness: its settings' values are never averaged together -------------------------------------------


def test_a_study_without_randomness_is_known_from_how_fi_ran_it(tmp_path: Path, monkeypatch) -> None:
    """Its rows carry no word on random draws (FI gives a setting and no seed), so a mean over unlike settings was filled as
    'mean over 243 settings, one run each', and half of the writer's list was such means."""
    monkeypatch.setattr(pv, "load", lambda *_a, **_k: pv.from_cells(_two_step_cells([2.0], [3.0])))
    (tmp_path / "code").mkdir()
    for entry, drew in (("run_cell", False), ("run_trial", None)):
        (tmp_path / "code" / "study.json").write_text(json.dumps({"entry": entry}), encoding="utf-8")
        rec = pv.records_of(tmp_path, None)
        assert rec.drew is drew and pv.resolve("err @ h=all", rec).filled is (drew is None)


def test_a_setting_with_no_number_is_not_read_as_zero_when_a_mean_is_judged() -> None:
    rec = _onset({2: 1.7})
    rec.drew = False
    assert pv.resolve("onset @ mixer=M1, size=all, cutoff=all", rec).filled, "one size gave 1.7, the others nothing"
    two = _onset({2: 1.7, 3: 2.4})
    two.drew = False
    assert "onset changes with size (from 1.700 to 2.400" in pv.resolve("onset @ mixer=M1, size=all, cutoff=all", two).hit.reason


# --- a comparison reads right by itself, after a colon and inside a sentence --------------------------------------------


def _pumps(labels=None, trials=(1.0, 1.1, 0.9, 1.0)):
    """Records of a made-up study: a pump's flow at two speeds and two loads beside what a formula gives."""
    cells = [{"cell": {"speed": s, "load": w}, "key": f"speed={s},load={w}", "planned": 4, "ok": 4, "failed": 0,
              "metrics": {"flow": {"values": list(trials)}, "flow_eq_raw": {"values": [1.0 if s == 1 or w == "low" else 5.0] * 4}}}
             for s in (1, 2, 3) for w in ("low", "high")]
    return pv.from_cells(cells, {"labels": labels or {"flow": "Flow, all runs", "speed": "Pump speed $v$", "load": "Load"}})


def _said(text, rec):
    return pv.without_marks(pv.fill_values(text, rec)[0])


def test_a_comparison_by_itself_is_a_sentence_that_names_what_where_and_against_what():
    """Before: 'consistent with flow eq raw (inside the measured 95% interval) at all 3 values of pump speed $v$ (1.00 times
    it)' stood as a paragraph, twice the same for two loads."""
    rec = _pumps()
    key = "{{v:flow @ speed=each, load=low | vs flow_eq_raw | as value of the flow equation}}"
    alone = _said(f"Text.\n\n{key}\n\nMore.", rec).split("\n\n")[1]
    assert alone == ("Flow, all runs, is consistent with the value of the flow equation (inside the measured 95% interval) at all 3 "
                     "values of Pump speed $v$ (at load = low; 1.00 times it).")
    assert _said(f"The two compare so: {key}. Next.", rec) == f"The two compare so: {alone} Next."
    assert _said(f"The two compare so:\n\n{key}", _pumps({"flow": "flow"})).startswith("The two compare so:\n\nThe flow is consistent")
    assert _said(f"At low load the flow is {key}. Next.", rec) == (
        "At low load the flow is " + alone.partition(" is ")[2] + " Next.")
    assert _said(f"At low load the flow is {key} Next.", rec).endswith("times it). Next.")
    assert _said(f"- {key}", rec) == "- " + alone.partition(" is ")[2][:-1]
    paper = pv.fill_values(f"{key}\n\nIt is: {key}.\n\nIt is {key} here.", rec)[0]
    assert pv.verify_marks(paper, rec).repaired == [] and pv.keys_in(paper) == [key[4:-2]]


def test_a_comparison_names_the_settings_that_came_out_otherwise():
    mixed = _said("{{v:flow @ speed=each, load=high | vs flow_eq_raw}}", _pumps())
    assert "consistent with the flow eq raw at pump speed $v$ = 1, below it at $v$ = 2 and 3 (at load = high; " in mixed, mixed
    one = _said("{{v:flow @ speed=2, load=high | vs flow_eq_raw}}", _pumps())
    assert one == "Flow, all runs, is below the flow eq raw at pump speed $v$ = 2, load = high (0.200 times it)."


def test_a_sentence_names_a_setting_in_full_once_and_by_its_symbol_after_that():
    rec = _pumps()
    said = "It rises along pump speed $v$ from 1 at Pump speed $v$ = 1 to 2 at pump speed $v$ = 3 (at load = high)."
    assert rec.named_once(said) == "It rises along pump speed $v$ from 1 at $v$ = 1 to 2 at $v$ = 3 (at load = high)."
    assert rec.named_once("At pump speed $v$ = 1.") == "At pump speed $v$ = 1."
    rec.protocol = {**rec.protocol, "labels": {**rec.protocol["labels"], "flow": "Volume $v$"}}
    assert rec.named_once(said) == said, "a symbol two names share says neither"


def test_a_spread_is_named_as_one_and_the_verdict_does_not_hang_on_the_place():
    rec = _pumps()
    key = "v:flow:sd @ speed=each, load=low | vs flow_eq_raw"
    assert _said("{{" + key + "}}", rec).startswith("The SD of Flow, all runs, is below the flow eq raw at all 3 values")
    forms = [pv.resolve(key, rec, *how) for how in ((False,) * 3, (True, False, False), (False, False, True))]
    assert len({tuple(f.numbers) for f in forms}) == 1 and all("below the flow eq raw" in f.text for f in forms)


def test_the_writers_name_is_used_only_where_the_plan_gives_none_and_types_no_result():
    named = _pumps({"flow_eq_raw": "Flow equation", "flow": "Flow"})
    assert "the Flow equation" in _said("{{v:flow @ speed=1, load=low | vs flow_eq_raw | as a guess}}", named)
    for words, why in (("value 0.98", "type a number (0.98)"), ("limit of 1e5", "type a number (1e5)"),
                       ("limit of 1,000", "type a number (1,000)"), ("limit less 5 %", "type a number (5 %)"), ("", "in a few plain words"), ("x" * 90, "in a few plain words")):
        got = pv.resolve(f"flow @ speed=1, load=low | vs flow_eq_raw | as {words}", _pumps())
        assert not got.filled and why in got.hit.reason, words
    assert "| as names a quantity" in pv.resolve("flow @ speed=1, load=low | as flow", _pumps()).hit.reason
    assert "as pump law" not in _said("{{trend:flow_eq_raw over speed @ load=low | as pump law}}", _pumps())
    assert _said("{{trend:flow_eq_raw over speed @ load=low | as pump law}}", _pumps()).startswith("The pump law shows no change")


def test_the_writer_is_told_which_quantities_have_a_name():
    block = pv.writer_block(_pumps())
    assert "names the quantity as the plan does: flow (Flow, all runs). The plan gives the other quantities no name" in block
    assert "no name a reader knows" not in pv.writer_block(_pumps({"flow": "Flow", "flow_eq_raw": "Flow equation"}))


def test_a_difference_that_is_the_rounding_of_its_two_numbers_is_zero():
    """Before: 1/3 | diff (1 - 1/1.5) read -5.551e-17."""
    cells = [{"cell": {"h": h}, "key": f"h={h}", "metrics": {"a": {"values": [a]}, "b": {"values": [b]}}}
             for h, a, b in ((1, 1 / 3, 1 - 1 / 1.5), (2, 3e-17, 1e-17))]
    rec = pv.from_cells(cells)
    assert pv.resolve("a @ h=1 | diff b", rec).text == "0"
    assert pv.resolve("a @ h=2 | diff b", rec).text == "2.000e-17"
    assert pv.resolve("a @ h=1 | rel_diff b", rec).text == "0"  # before: -1.110e-16
    assert pv.resolve("a @ h=2 | rel_diff b", rec).text == "2.000"


def test_two_quantities_that_differ_only_in_the_bracket_of_their_names_are_told_apart():
    """A derived result's title counts among the plan's names, so its bracket and the label's are both kept."""
    rec = _pumps()
    rec.protocol = {"metrics": [{"id": "flow", "label": "Flow rate (measured)"}],
                    "derived": [{"id": "flow_eq_raw", "label": "what the equation gives", "title": "Flow rate (theory)"}]}
    said = _said("{{v:flow @ speed=each, load=low | vs flow_eq_raw}}", rec)
    assert said.startswith("Flow rate (measured) is consistent with the Flow rate (theory) "), said


def test_the_settings_that_came_out_otherwise_carry_their_unit():
    rec = _pumps({"flow": "Flow", "speed": "Pump speed (mm/s)", "load": "Load"})
    assert "below it at pump speed = 2 and 3 mm/s (at load = high; " in _said("{{v:flow @ speed=each, load=high | vs flow_eq_raw}}", rec)


def _smallest_cost(values: dict, error: float | None = None, derived: bool = False) -> pv.Records:
    """A plan that declares the least cost of a route the smallest over routes, at a few loads; ``values``: load -> the runs' values."""
    cells = [{"cell": {"load": n}, "key": f"load={n}", "metrics": {
        "least_cost": {"values": vs, "trials": list(range(len(vs))), **({"derived": True} if derived else {})},
        **({"least_cost_error": {"values": [error] * len(vs), "trials": list(range(len(vs)))}} if error else {}),
        "trips": {"values": [3.0, 4.0], "trials": [0, 1]}}} for n, vs in values.items()]
    spec = {"id": "least_cost", "kind": "smallest", "over": ["design"], "estimand": "e", "unit": "u", "exact": False}
    return pv.from_cells(cells, {"grid": {"load": list(values)}, "metrics": [spec]})


@pytest.mark.parametrize("derived", [True, False])
def test_a_declared_smallest_with_one_value_and_no_error_gives_the_value_and_says_it_has_no_interval(derived: bool) -> None:
    """The table printed the value while the text of the same paper read "not recorded", so its sentence was taken out."""
    from core import asked_tables as at

    rec = _smallest_cost({10: [42.6025], 20: [317.9566]}, derived=derived)
    got = pv.resolve("{{v:least_cost @ load=10}}", rec)
    assert got.text == "42.60 (no interval: no error above 0 is recorded for it)" and got.numbers == [42.6025]
    assert at._number(rec, "least_cost", {"load": 10}) == (42.6025, None, "")  # the table reads the same value
    text, _values = pv.fill_values("It costs {{v:least_cost @ load=10}} against {{v:least_cost @ load=20}}.", rec)
    assert pv.without_marks(text) == "It costs 42.60 (no interval) against 318.0 (no interval)."
    assert "no interval: no error above 0 is recorded for it" in pv.bounds_list("{{v:least_cost @ load=10}}", rec)
    assert "- {{v:least_cost @ load=10}} -> 42.60 (no interval" in pv.sheet(rec)
    asked = pv.resolve("{{v:least_cost:ci @ load=10}}", rec)  # the ends of an interval there is none of
    assert not asked.filled and "use the value alone" in asked.hit.reason
    spread = pv.resolve("{{v:least_cost @ load=each | range}}", rec)
    assert spread.text == "42.60 to 318.0 (in each setting, no interval: no error above 0 is recorded for it)"


def test_no_smallest_is_named_between_values_whose_errors_are_not_recorded() -> None:
    rec = _smallest_cost({10: [5.1], 20: [5.2]}, derived=True)
    for key in ("load=all", "load=each | min", "load=each | argmin"):
        got = pv.resolve("{{v:least_cost @ %s}}" % key, rec)
        assert not got.filled and "cannot say which is the smallest" in got.hit.reason, key
    for op in ("| vs 4", "| minus load=20"):
        assert not pv.resolve("{{v:least_cost @ load=10 %s}}" % op, rec).filled
    runs = pv.resolve("{{v:least_cost @ load=10}}", _smallest_cost({10: [5.1, 5.2]}))  # two runs, no error
    assert not runs.filled and "cannot say which is the smallest" in runs.hit.reason
    judged = pv.resolve("{{v:least_cost @ load=10}}", _smallest_cost({10: [5.1, 5.2]}, error=0.1))
    assert judged.text.startswith("at most ")


def test_the_sheet_says_which_quantity_has_no_value_to_place_and_why() -> None:
    """The list of the study's quantities named it and no line said it has no value, so the writer built its first sentence on it."""
    told = [line for line in pv.writer_block(_smallest_cost({10: [5.1, 5.2], 20: [6.1, 6.0]})).splitlines()
            if line.startswith("No value FI can place")]
    assert len(told) == 1 and "need" in told[0] and ": least_cost (" in told[0] and "cannot say which is the smallest" in told[0]
    assert "No value FI can place" not in pv.writer_block(_smallest_cost({10: [5.1], 20: [6.1]}))


def test_a_whole_number_found_without_an_error_is_printed_as_the_record_holds_it() -> None:
    assert pv.resolve("{{v:least_cost @ load=10}}", _smallest_cost({10: [3.0], 20: [14281.0]}, derived=True)).text.startswith("3 (")


def test_one_value_declared_exact_has_no_interval_of_no_width() -> None:
    rec = pv.from_cells([{"cell": {"load": 10}, "key": "load=10", "metrics": {"least_cost": {"values": [5.1], "trials": [0]}}}],
                        {"grid": {"load": [10, 20]}, "metrics": [{"id": "least_cost", "kind": "smallest", "over": ["design"], "exact": True}]})
    assert pv.resolve("{{v:least_cost @ load=10}}", rec).text == "5.1"
    # an error the run did record keeps its interval, however narrow
    assert "95% CI" in pv.resolve("{{v:least_cost @ load=10}}", _smallest_cost({10: [1.0], 20: [2.0]}, error=1e-18)).text


def test_the_list_ranks_no_setting_whose_value_has_no_interval() -> None:
    """More settings than the list holds: it shows the ends of each quantity, and called a value that cannot be judged the lowest."""
    def shown(values, error=None, judged=()):
        rec = _smallest_cost(values, error=error)
        if judged:
            rec = pv.from_cells([{**c, "metrics": {k: m for k, m in c["metrics"].items() if k != "least_cost_error" or c["cell"]["load"] in judged}}
                                 for c in rec.cells], rec.protocol)
        lines = pv.sheet(rec).splitlines()
        at = next(i for i, line in enumerate(lines) if line.startswith("least_cost: "))
        return lines[at], [line.split("load=")[1].split("}")[0] for line in lines[at + 1:at + 3]]

    many = {n: [float(200 - n)] for n in range(1, 200)}
    heading, ends = shown(many)
    assert "the first and the last of 199 settings" in heading and "do not say which" in heading and ends == ["1", "199"]
    heading, ends = shown(many, error=0.1)
    assert "lowest and highest of FI's value" in heading and "not ranked" not in heading and ends == ["199", "1"]
    heading, ends = shown(many, error=0.1, judged=(50, 60, 70))
    assert "196 of the 199 settings have a value with no interval and are not ranked" in heading and ends == ["70", "50"]


def test_a_setting_named_all_is_that_setting_and_not_the_pool_of_them(tmp_path):
    """A study's groups were ``all``, ``major`` and ``minor``: ``group=all`` pooled the three, so every value that differs
    between them printed "not recorded", and the others said how many trials of the other groups gave none."""
    def cell(group: str, x: float) -> dict:
        return {"cell": {"d": 1, "group": group}, "key": f"d=1,group={group}", "planned": 3, "ok": 3, "failed": 0,
                "metrics": {"life_h": {"values": [x, x, x]}}}

    protocol = {"metrics": [{"id": "life_h", "kind": "mean"}], "grid": {"d": [1], "group": ["all", "old", "new"]}}
    rec = pv.from_cells([cell("all", 5.0), cell("old", 4.0), cell("new", 7.0)], protocol)
    assert pv.resolve("life_h @ group=all", rec).text == "5"
    assert "not recorded" not in pv.resolve("life_h @ group=old | ratio @ group=all", rec).text
    other = pv.from_cells([cell("young", 5.0), cell("old", 4.0), cell("new", 7.0)], protocol)
    assert not pv.resolve("life_h @ group=all", other).filled, "with no setting of that name it still pools them"
