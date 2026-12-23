"""A reported standard error or interval FI measured not to match the trials, with the repairs spent (core/trial_checks.py
``DISCLOSE``): the quest goes on, the paper and the quality report say at which settings it was measured, and the settings
where it matched are left as they are. A fault that is not about a reported uncertainty (the multiplier the plan fixes,
failed trials) still stops. Neutral made-up study: a mean of noisy draws with a declared true value."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from core import frozen_protocol, paper_facts, quality_report, result_checks, trial_checks as tc

from tests.test_trial_checks import _proto, known

N = 200
KEYS = [f"noise={s},n={n}" for s in (0.1, 0.2) for n in (5, 10, 20)]


def _cells(factor: dict[str, float] | None = None, interval: bool = False, n_trials: int = N) -> list[dict[str, Any]]:
    """Trials of a mean of ``n`` draws (true value 1.0): the reported standard error is the usual one, times ``factor[key]``
    where a fault is planted."""
    factor = factor or {}
    rng = random.Random(7)
    out = []
    for key in KEYS:
        sigma = float(key.split(",")[0].split("=")[1])
        n = int(key.split("n=")[1])
        est, se, lo, hi = [], [], [], []
        for _ in range(n_trials):
            x = [rng.gauss(1.0, sigma) for _ in range(n)]
            m = sum(x) / n
            s = (sum((v - m) ** 2 for v in x) / (n - 1)) ** 0.5 / n ** 0.5 * factor.get(key, 1.0)
            est.append(m)
            se.append(s)
            lo.append(m - 1.96 * s)
            hi.append(m + 1.96 * s)
        metrics = {"x_hat": est, "x_se": se, **({"x_lo": lo, "x_hi": hi} if interval else {})}
        out.append({"key": key, "cell": {}, "planned": n_trials, "failed": 0,
                    "metrics": {k: {"values": v, "trials": list(range(n_trials))} for k, v in metrics.items()}})
    return out


def _plan() -> dict[str, Any]:
    return _proto(known("x_hat", 1.0, se="x_se"))


def _judge(cells: list[dict[str, Any]], *, left: bool) -> tc.Verdict:
    return tc.judge(cells, _plan(), None, None, repairs_left=left)


def _quest(tmp_path: Path, verdict: tc.Verdict) -> Path:
    root = tmp_path / "q"
    (root / ".fi").mkdir(parents=True)
    frozen_protocol.freeze(root, {"grid": {"n": [5, 10]}, "runs_per_setting": N}, approved_by="test", source="test")
    tc.write_record(root, verdict.record())
    return root


def _disclosed(root: Path) -> list[paper_facts.Item]:
    return [i for i in paper_facts.required_items(root) if i.kind == paper_facts.CALIBRATION
            and "measured not to match" in i.name]


def test_honest_one_setting_off_is_kept_and_scoped_once_the_repairs_are_spent(tmp_path: Path) -> None:
    cells = _cells({KEYS[0]: 3.0})  # one setting's reported error is too large; the others are right
    first = _judge(cells, left=True)
    assert first.action == tc.REPAIR  # FI still sends the code back first
    v = _judge(cells, left=False)
    assert v.action == tc.DISCLOSE, v.say
    [q] = v.calibration.faults
    assert q.kind == "se_ratio" and [s.key for s in q.settings if s.gross] == [KEYS[0]]
    root = _quest(tmp_path, v)
    [item] = _disclosed(root)
    assert KEYS[0] in item.sentence and "1 of 6 settings" in item.sentence and "from 200 trials" in item.sentence
    assert "At the other 5 settings the value measured was within the range FI accepts" in item.sentence
    assert "measured to agree" not in item.sentence
    assert KEYS[1] not in item.sentence
    assert "not presented as" in item.sentence
    lines = quality_report._trial_checks_summary(quality_report._Quest(root))["lines"]
    assert any("measured not to match at: " + KEYS[0] in ln and "the other 5 of 6 settings: within the range FI accepts" in ln
               for ln in lines)


def test_planted_error_times_three_everywhere_is_sent_back_then_still_stops() -> None:
    cells = _cells({k: 3.0 for k in KEYS})
    assert _judge(cells, left=True).action == tc.REPAIR  # caught and sent back for repair
    v = _judge(cells, left=False)
    [q] = v.calibration.faults
    assert q.gross == len(KEYS) and q.pooled is not None and q.pooled.gross  # wrong over all settings together
    assert v.action == tc.STOP  # a fault everywhere is never kept: nothing it can vouch for


def test_a_standard_error_on_the_wrong_scale_everywhere_stops() -> None:
    v = _judge(_cells({k: 16.0 for k in KEYS}), left=False)
    assert v.action == tc.STOP and v.calibration.faults[0].pooled.gross


def test_planted_error_times_three_at_half_the_settings_names_exactly_those(tmp_path: Path) -> None:
    wrong = KEYS[::2]
    cells = _cells({k: 3.0 for k in wrong})
    assert _judge(cells, left=True).action == tc.REPAIR
    v = _judge(cells, left=False)
    assert v.action == tc.DISCLOSE
    [q] = v.calibration.faults
    assert sorted(s.key for s in q.settings if s.gross) == sorted(wrong)
    [item] = _disclosed(_quest(tmp_path, v))
    assert "3 of 6 settings" in item.sentence and all(k in item.sentence for k in wrong)
    assert not any(k in item.sentence for k in KEYS if k not in wrong)


def test_an_interval_measured_to_miss_is_disclosed_as_not_valid_at_its_level(tmp_path: Path) -> None:
    cells = _cells({KEYS[0]: 0.3}, interval=True)  # intervals far too narrow at one setting
    plan = _proto(known("x_hat", 1.0, interval=("x_lo", "x_hi")))
    assert tc.judge(cells, plan, None, None, repairs_left=True).action == tc.REPAIR
    v = tc.judge(cells, plan, None, None, repairs_left=False)
    assert v.action == tc.DISCLOSE
    [item] = _disclosed(_quest(tmp_path, v))
    assert "95% intervals" in item.sentence and "not presented as valid 95% intervals" in item.sentence
    assert KEYS[0] in item.sentence and KEYS[1] not in item.sentence


def test_failed_trials_with_a_standing_calibration_fault_still_stop() -> None:
    cells = _cells({KEYS[0]: 3.0})
    cells[1]["failed"] = N  # most trials of another setting failed: not a reported-uncertainty result alone
    cells[1]["planned"] = N
    v = _judge(cells, left=False)
    assert v.action == tc.STOP


def test_a_multiplier_the_plan_does_not_fix_still_stops() -> None:
    cells = _cells(interval=True)
    plan = _proto(known("x_hat", 1.0, se="x_se", interval=("x_lo", "x_hi"), df=3))  # the code used 1.96, the plan fixes t(3)
    v = tc.judge(cells, plan, None, None, repairs_left=False)
    assert v.action == tc.STOP and any(q.kind == "multiplier" for q in v.calibration.faults)


def test_the_runner_goes_on_when_a_disclosed_fault_stands(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from core.trial_runner import TrialsRunner

    root = tmp_path / "q"
    (root / "raw").mkdir(parents=True)
    (root / "code").mkdir()
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": _cells({KEYS[0]: 3.0}), "thresholds": {}}),
                                              encoding="utf-8")
    plan = _plan()
    runner = TrialsRunner(object(), quest_root=root, protocol=lambda: plan, deterministic=False,
                          simulate=root / "code" / "simulate.py", analysis=root / "code" / "analysis.py",
                          repairs_left=lambda: False)
    run = SimpleNamespace(summary_path=root / "raw" / "trials.json", cells=[], stderr=lambda: "")
    assert runner._check_trials(run, plan, 0.0) is None and not getattr(runner, "trial_fault", None)
    assert tc.read_record(root)["action"] == tc.DISCLOSE
    runner = TrialsRunner(object(), quest_root=root, protocol=lambda: plan, deterministic=False,
                          simulate=root / "code" / "simulate.py", analysis=root / "code" / "analysis.py",
                          repairs_left=lambda: True)
    assert runner._check_trials(run, plan, 0.0).returncode == 1 and runner.trial_fault["action"] == tc.REPAIR


def test_a_setting_off_but_not_grossly_is_named_and_not_called_in_agreement(tmp_path: Path) -> None:
    cells = _cells({KEYS[0]: 3.0, KEYS[1]: 1.3}, n_trials=2000)  # one gross, one off by more than chance but not grossly
    v = _judge(cells, left=False)
    assert v.action == tc.DISCLOSE, v.say
    root = _quest(tmp_path, v)
    [item] = _disclosed(root)
    assert "measured to agree" not in item.sentence
    assert "though not grossly" in item.sentence and KEYS[1] in item.sentence and "At the other 4 settings" in item.sentence
    lines = quality_report._trial_checks_summary(quality_report._Quest(root))["lines"]
    assert any("off by more than chance explains, though not grossly" in ln for ln in lines)


def _shared_ledger(root: Path, keys: list[str], trials: int) -> None:
    rows = []
    for key in keys:
        rows.append({"event": "planned", "cell": key, "trials": trials})
        rows += [{"event": "trial", "cell": key, "trial": t, "seed": 1000 + t, "status": "ok"} for t in range(trials)]
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _paired_interval_cells(hits: int, trials: int) -> list[dict[str, Any]]:
    out = []
    for key in KEYS[:2]:
        est = [1.0 + 0.01 * ((t % 7) - 3) for t in range(trials)]
        lo = [0.5 if t < hits else 2.0 for t in range(trials)]  # the same trials miss in both settings: the same draws
        hi = [1.5 if t < hits else 3.0 for t in range(trials)]
        out.append({"key": key, "cell": {}, "planned": trials, "failed": 0, "metrics": {
            k: {"values": v, "trials": list(range(trials))} for k, v in (("x_hat", est), ("x_lo", lo), ("x_hi", hi))}})
    return out


def test_settings_that_share_their_draws_count_each_draw_once_in_the_pooled_measure(tmp_path: Path) -> None:
    # two settings, 100 trials each on the same 100 seeds, the same 73 trials cover: 100 draws, not 200 independent trials
    root = tmp_path / "q"
    root.mkdir()
    _shared_ledger(root, KEYS[:2], 100)
    cells, plan = _paired_interval_cells(73, 100), _proto(known("x_hat", 1.0, interval=("x_lo", "x_hi")))
    shared = tc.judge(cells, plan, None, None, repairs_left=False, quest_root=root)
    assert not any(q.pooled and q.pooled.gross for q in shared.calibration.faults)
    [q] = [q for q in shared.calibration.quantities if q.kind == "coverage"]
    assert q.pooled.n == 100  # distinct draws
    alone = tc.judge(cells, plan, None, None, repairs_left=False)  # no ledger: the trials are taken as independent
    assert any(q.pooled and q.pooled.gross for q in alone.calibration.faults)


def _disclosed_quest(tmp_path: Path):
    from types import SimpleNamespace

    from core.trial_runner import TrialsRunner

    root = tmp_path / "q"
    (root / "raw").mkdir(parents=True)
    (root / "code").mkdir()
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": _cells({KEYS[0]: 3.0}, interval=True), "thresholds": {}}),
                                              encoding="utf-8")
    plan = _proto(known("x_hat", 1.0, se="x_se", interval=("x_lo", "x_hi")))
    runner = TrialsRunner(object(), quest_root=root, protocol=lambda: plan, deterministic=False,
                          simulate=root / "code" / "simulate.py", analysis=root / "code" / "analysis.py",
                          repairs_left=lambda: False)
    run = SimpleNamespace(summary_path=root / "raw" / "trials.json", cells=[], stderr=lambda: "")
    assert runner._check_trials(run, plan, 0.0) is None
    assert tc.read_record(root)["action"] == tc.DISCLOSE
    return root, runner, run


def test_the_error_and_interval_of_a_disclosed_setting_are_not_handed_on(tmp_path: Path) -> None:
    from core import paper_values, trial_table

    root, runner, run = _disclosed_quest(tmp_path)
    assert tc.withheld_values(root) == {KEYS[0]: {"x_se", "x_lo", "x_hi"}}
    # what the analysis reads: the estimate stays everywhere, the error and interval are gone at the marked setting only
    data = json.loads(runner._without_left_out(run.summary_path).read_text(encoding="utf-8"))
    by = {c["key"]: set(c["metrics"]) for c in data["cells"]}
    assert by[KEYS[0]] == {"x_hat"} and all(by[k] == {"x_hat", "x_se", "x_lo", "x_hi"} for k in KEYS[1:])
    # the results table and the paper's numbers read the same record
    table = {c["key"]: set(c["metrics"]) for c in trial_table._record(root)}
    assert table[KEYS[0]] == {"x_hat"} and table[KEYS[1]] == {"x_hat", "x_se", "x_lo", "x_hi"}
    rec = paper_values.load(root, _plan())
    assert {c["key"]: set(c["metrics"]) for c in rec.cells}[KEYS[0]] == {"x_hat"}
    # FI's own record is unchanged
    own = json.loads((root / "raw" / "trials.json").read_text(encoding="utf-8"))["cells"][0]["metrics"]
    assert {"x_se", "x_lo", "x_hi"} <= set(own)


def test_nothing_is_withheld_when_the_record_is_not_a_disclosure(tmp_path: Path) -> None:
    root, _runner, _run = _disclosed_quest(tmp_path)
    rec = tc.read_record(root)
    rec["action"] = tc.REPAIR
    tc.write_record(root, rec)
    assert tc.withheld_values(root) == {}


# ---- the analysis copy's raw record, the record that cannot be kept, partly shared draws, the words' scope ----------------

SIM = """
import random

def run_trial(cell, trial_id, seed):
    rng = random.Random(seed)
    sigma = float(cell["sigma"])
    n = 8
    x = [rng.gauss(1.0, sigma) for _ in range(n)]
    m = sum(x) / n
    se = (sum((v - m) ** 2 for v in x) / (n - 1)) ** 0.5 / n ** 0.5
    if cell["sigma"] == 0.2:
        se *= 3.0  # the planted fault, at one setting
    return {"x_hat": m, "x_se": se, "x_lo": m - 2.4 * se, "x_hi": m + 2.4 * se}
"""

PEEK = """
import json, os
from pathlib import Path
via_trials = json.load(open(os.environ["FI_TRIALS"]))["cells"]
via_raw = json.load(open(Path(os.environ["FI_RAW_DIR"]) / "trials.json"))["cells"]
def cols(cells):
    return {str(c["cell"]["sigma"]): sorted(c["metrics"]) for c in cells}
print("RESULT_JSON: " + json.dumps({"trials": cols(via_trials), "raw": cols(via_raw)}))
"""


def _end_to_end(tmp_path: Path, left: bool):
    import asyncio
    import sys

    from core import trial_runner
    from core.execution import SharedInterpreterExecutor

    root = tmp_path / "quest"
    (root / "code").mkdir(parents=True)
    (root / "code" / "simulate.py").write_text(SIM, encoding="utf-8")
    (root / "code" / "experiment.py").write_text(PEEK, encoding="utf-8")
    plan = {"grid": {"sigma": [0.1, 0.15, 0.2, 0.25]}, "runs_per_setting": 300,
            "metrics": [known("x_hat", 1.0, se="x_se", interval=("x_lo", "x_hi"))]}
    runner = trial_runner.TrialsRunner(
        SharedInterpreterExecutor(python_version=f"{sys.version_info[0]}.{sys.version_info[1]}"), quest_root=root,
        protocol=plan, deterministic=False, simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py",
        repairs_left=lambda: left)
    result = asyncio.run(runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=300,
                                        env={"FI_REPLICATE_SEED": "0"}))
    return root, runner, result


def test_the_folder_the_analysis_reads_raw_trials_from_holds_no_withheld_column(tmp_path: Path) -> None:
    root, runner, result = _end_to_end(tmp_path, left=False)
    assert result.returncode == 0, result.stderr[-800:]
    assert tc.read_record(root)["action"] == tc.DISCLOSE
    seen = json.loads(result.stdout.split("RESULT_JSON: ", 1)[1].splitlines()[0])
    full = ["x_hat", "x_hi", "x_lo", "x_se"]
    for via in ("trials", "raw"):  # FI_TRIALS and FI_RAW_DIR/trials.json give the same filtered record
        assert seen[via]["0.2"] == ["x_hat"] and all(seen[via][k] == full for k in ("0.1", "0.15", "0.25")), (via, seen)
    own = json.loads((root / "raw" / "trials.json").read_text(encoding="utf-8"))["cells"]
    assert all(sorted(c["metrics"]) == full for c in own)  # the quest's own record is untouched


def test_a_disclosure_that_cannot_be_recorded_is_a_stop_not_an_unfiltered_hand_on(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from core.trial_runner import TrialsRunner

    root, _runner, run = _disclosed_quest(tmp_path)
    plan = _proto(known("x_hat", 1.0, se="x_se", interval=("x_lo", "x_hi")))
    (root / ".fi" / "trial_checks.json").unlink()
    (root / ".fi" / "trial_checks.json").mkdir()  # the record cannot be written
    runner = TrialsRunner(object(), quest_root=root, protocol=lambda: plan, deterministic=False,
                          simulate=root / "code" / "simulate.py", analysis=root / "code" / "analysis.py",
                          repairs_left=lambda: False)
    sent = runner._check_trials(SimpleNamespace(summary_path=run.summary_path, cells=[], stderr=lambda: ""), plan, 0.0)
    assert sent is not None and sent.returncode == 1 and runner.trial_fault["action"] == tc.STOP
    assert "could not" in runner.trial_fault["say"]


def test_partly_shared_draws_count_each_draw_once_in_the_pooled_coverage(tmp_path: Path) -> None:
    # A runs seeds 0-99, B runs seeds 0-49 and 100-149: the 50 shared draws cover in both, each side's own 50 cover 24 times
    root = tmp_path / "q"
    (root / "raw").mkdir(parents=True)
    rows = []
    seeds = {KEYS[0]: list(range(100)), KEYS[1]: list(range(50)) + list(range(100, 150))}
    for key, ss in seeds.items():
        rows.append({"event": "planned", "cell": key, "trials": 100})
        rows += [{"event": "trial", "cell": key, "trial": t, "seed": sd, "status": "ok"} for t, sd in enumerate(ss)]
    (root / "raw" / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cells = []
    for key, ss in seeds.items():
        hit = [1 if (sd < 50 or (sd - (50 if sd >= 100 else 0)) % 50 < 24) else 0 for sd in ss]
        cells.append({"key": key, "cell": {}, "planned": 100, "failed": 0, "metrics": {
            "x_hat": {"values": [1.0 + 0.01 * ((t % 7) - 3) for t in range(100)], "trials": list(range(100))},
            "x_lo": {"values": [0.5 if h else 2.0 for h in hit], "trials": list(range(100))},
            "x_hi": {"values": [1.5 if h else 3.0 for h in hit], "trials": list(range(100))}}})
    plan = _proto(known("x_hat", 1.0, interval=("x_lo", "x_hi")))
    v = tc.judge(cells, plan, None, None, repairs_left=False, quest_root=root)
    [q] = [q for q in v.calibration.quantities if q.kind == "coverage"]
    assert q.pooled.n == 150 and abs(q.pooled.value - 98 / 150) < 1e-9  # not 111/150 = 0.74
    assert q.pooled.gross and v.action == tc.STOP


def test_the_words_name_which_settings_are_withheld_and_which_are_kept_as_reported(tmp_path: Path) -> None:
    cells = _cells({KEYS[0]: 3.0, KEYS[1]: 1.3}, n_trials=2000)
    [item] = _disclosed(_quest(tmp_path, _judge(cells, left=False)))
    text = item.sentence
    assert "for the setting named above is therefore not presented" in text
    assert "FI does not hand on the reported error or interval of the setting named above" in text
    assert "the reported error and interval of that setting are kept as reported" in text
    assert "these settings" not in text


# ---- an estimate that only serves to check the code ---------------------------------------------------------------------------


def _checked_plan(**over: Any) -> dict[str, Any]:
    """The topic asks for ``speed``; ``x_hat`` has a true value only to check the code, at the settings of one check."""
    plan = _plan()
    plan["metrics"].append({"id": "speed", "label": "Speed", "estimand": "mean speed", "kind": "mean", "unit": "one trial",
                            "role": "result"})
    return {**plan, "topic_map": [{"item": "Q1", "by": "metric:speed"}],
            "oracles": [{"name": "known mean", "measure": "x_hat", "expected": 1.0}], **over}


def _off_everywhere() -> list[dict[str, Any]]:
    """``x_hat`` is far from the true value at every setting, and only the first 60 of 200 runs give it."""
    cells = _cells()
    for c in cells:
        for m in c["metrics"].values():
            m["values"], m["trials"] = [v - 50 for v in m["values"][:60]], m["trials"][:60]
        c["metrics"]["speed"] = {"values": [2.0 + i / 100 for i in range(N)], "trials": list(range(N))}
    return cells


def _with_check(tmp_path: Path, passed: bool | None) -> Path:
    root = tmp_path / "q"
    (root / "needs").mkdir(parents=True)
    (root / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "ok", "attempts": [
        {"judged": [{"name": "known mean", "passed_by_engine": passed}]}]}), encoding="utf-8")
    return root


def test_replay_an_estimate_that_only_checks_the_code_does_not_stop_the_study(tmp_path: Path) -> None:
    """A real study ran every trial and stopped on an estimate the topic does not ask for: its true value holds only at the
    settings of its own checks, which it had passed, and the code gave it in the first runs of a setting only."""
    root, cells = _with_check(tmp_path, True), _off_everywhere()
    for left in (True, False):  # no repair either: it would run the whole study again for a number that is not reported
        v = tc.judge(cells, _checked_plan(), None, None, repairs_left=left, quest_root=root)
        assert v.action == tc.SET_ASIDE and v.set_aside == ["x_hat", "x_se"] and not v.directive
    assert tc.judge(cells, _checked_plan(), None, None, repairs_left=False).action == tc.STOP  # with no record of the check
    root = tmp_path / "ran"
    (root / ".fi").mkdir(parents=True)
    frozen_protocol.freeze(root, _checked_plan(runs_per_setting=N), approved_by="test", source="test")
    tc.write_record(root, v.record())
    assert set(result_checks.left_out_by_record(root)) == {"x_hat", "x_se"}  # what every later step reads
    [item] = [i for i in paper_facts.required_items(root) if i.kind == paper_facts.LEFT_OUT]
    assert "x_hat" in item.sentence and "not at 6 of the study's 6 settings" in item.sentence
    assert any("the study went on without it" in ln
               for ln in quality_report._trial_checks_summary(quality_report._Quest(root))["lines"])


def test_a_fault_of_an_estimate_still_stops_when_it_matters_or_the_code_is_not_shown_right(tmp_path: Path) -> None:
    root, cells = _with_check(tmp_path, True), _off_everywhere()

    def act(plan: dict[str, Any], at: Path = root) -> str:
        return tc.judge(cells, plan, None, None, repairs_left=False, quest_root=at).action

    assert act(_checked_plan()) == tc.SET_ASIDE
    assert act(_checked_plan(topic_map=[{"item": "Q1", "by": "metric:speed"}, {"item": "Q2", "by": "metric:x_hat"}])) == tc.STOP
    assert act(_checked_plan(topic_map=[])) == tc.STOP, "the plan does not say what the topic asks"
    assert act(_checked_plan(oracles=[])) == tc.STOP, "no check shows the code right"
    plan = _checked_plan()
    plan["metrics"][-1]["estimand"] = "x_hat times the length"
    assert act(plan) == tc.STOP, "a result the topic asks for is defined by it"
    for used in ({"topic_map": [{"item": "Q1", "by": "metric:speed"}, {"item": "Q2", "by": "x_hat"}]},
                 {"derived": [{"id": "twice", "inputs": ["x_hat"]}]}, {"comparisons": [{"metric": "x_hat"}]},
                 {"optimisation": {"objective": "x_se"}}, {"definitions": [{"metric": "speed", "defined_as": "2 * x_hat"}]},
                 {"dependent_map": {"the mean": {"by": ["x_hat"]}}}, {"a_part_fi_does_not_know": "x_hat"}):
        assert act(_checked_plan(**used)) == tc.STOP, used
    for named in ({"definitions": [{"metric": "x_hat", "defined_as": "the mean of the draws"}]}, {"labels": {"x_hat": "Mean"}},
                  {"dependent_map": {"the speed": {"by": ["speed"]}, "the mean": {"by": ["x_hat"]}}}):
        assert act(_checked_plan(**named)) == tc.SET_ASIDE, named
    for n, passed in enumerate((False, None)):
        assert act(_checked_plan(), _with_check(tmp_path / str(n), passed)) == tc.STOP, "its own check is not met"
