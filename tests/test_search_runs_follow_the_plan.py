"""A search study's runs per setting follow the plan's count when the time left fits it, and what ran is said.

The plan states how many runs each setting gets (``runs_per_setting``) and the fewest it accepts
(``min_runs_per_setting``). In a search study the settings are run again at the best design found after the search
(core/optimise.py ``run_at_best``): that pass asks for the plan's count, runs as many as the time left fits at the price
of the search's own coarse scan, and never fewer than FI's own count (two runs, the fewest that give a spread between
runs, or the search's runs per design when that is higher). A finished pass stays kept when the time left differs on a
re-entry. The paper (core/paper_facts.py, the "fewer runs" item) and the set-up figure (core/setup_flow.py) state the
runs FI's ledger holds against the plan's count, from FI's records. Neutral toy simulations."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from core import frozen_protocol, optimise, paper_facts, setup_flow
from core import optimise_search as osearch
from tests.test_optimise_runner import LocalExecutor, _block, _count, _quest

# A toy with randomness: each trial draws its own noise from FI's seed.
NOISY = '''\
import os, random


def run_trial(cell, trial_id, seed):
    import uuid as _uuid
    os.makedirs(r"__COUNT__", exist_ok=True)
    with open(os.path.join(r"__COUNT__", _uuid.uuid4().hex), "w", encoding="utf-8") as fh:
        fh.write("1")
    noise = random.Random(seed).gauss(0.0, 0.01)
    x, y = cell["x"], cell["y"]
    return {"f": cell["scale"] * ((x - 2) ** 2 + (y + 1) ** 2) + noise, "g": x + y}
'''

ANALYSIS = ("import json, os\nbest = json.load(open(os.environ['FI_BEST_DESIGN']))\n"
            "print('RESULT_JSON: ' + json.dumps({'best_f': best['best']['objective']}))\n")
GRID = {"scale": [1.0, 2.0, 3.0]}


def _protocol(plan: int | None = 4, least: int | None = 3, **changes) -> dict:
    protocol = {"optimisation": _block(**{"evaluation_budget": {"starts": 2, "per_start": 12}, "grid": GRID,
                                          **changes})}
    if plan is not None:
        protocol["runs_per_setting"] = plan
    if least is not None:
        protocol["min_runs_per_setting"] = least
    return protocol


async def _searched(tmp_path: Path, protocol: dict) -> Path:
    """A search with its coarse scan and its check done (OptimisationRunner), then the pass at the best design taken away
    and the scan's rows put back, as they stand before ``run_at_best``."""
    root = _quest(tmp_path, NOISY)
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    runner = optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol=protocol,
                                         simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py")
    result = await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=300)
    assert result.returncode == 0, result.stderr
    (root / osearch.AT_BEST_RECORD).unlink()
    for name in ("trials.json", "ledger.jsonl"):
        shutil.copyfile(root / optimise.SCAN_DIR / name, root / "raw" / name)
    return root


def _timed(root: Path, wall_s: float | None, *, key: str | None = None, per: int = 1) -> None:
    """FI's record of the scan's wall time (``.fi/run_facts.json``), set to a known value, for the toy's 3 settings with
    ``per`` runs each (the search's runs per design): one run at each of the 3 settings is then priced at ``wall_s / per``
    x 1.2."""
    path = root / ".fi" / "run_facts.json"
    facts = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    search_key = json.loads((root / optimise.RECORD).read_text(encoding="utf-8"))["key"]
    facts["trials_run"] = {"key": search_key if key is None else key, "wall_s": wall_s, "trials": 3 * per, "cells": 3}
    path.write_text(json.dumps(facts), encoding="utf-8")


async def _again(root: Path, protocol: dict, timeout_s: int) -> dict:
    return await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                      timeout_s=timeout_s)


def _planned(root: Path) -> dict[str, int]:
    rows = [json.loads(line) for line in (root / "raw" / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return {r["cell"]: r["trials"] for r in rows if r.get("event") == "planned"}


def _fewer_runs(root: Path, protocol: dict) -> str:
    if not (root / "needs" / "FROZEN_PROTOCOL.json").is_file():
        frozen_protocol.freeze(root, protocol, approved_by="test", source="test")
    said = [i.sentence for i in paper_facts.required_items(root) if i.kind == paper_facts.FEWER_RUNS]
    assert len(said) <= 1
    return said[0] if said else ""


# ---- 1, 2, 6: the pass at the best design --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_rerun_at_the_best_design_gets_the_plans_count_when_it_fits(tmp_path: Path) -> None:
    protocol = _protocol()
    root = await _searched(tmp_path, protocol)
    _timed(root, 1.0)
    rec = await _again(root, protocol, 300)
    assert rec["done"] is True and rec["runs"] == 4, rec
    assert rec["asked"] == 4 and rec["fewest"] == 3 and rec["fit"] == 250 and rec["price_s"] == pytest.approx(1.2)
    assert set(_planned(root).values()) == {4}, "the ledger plans the plan's count at every setting"
    assert _fewer_runs(root, protocol) == "", "the plan's count ran: nothing to say"


@pytest.mark.asyncio
async def test_a_rerun_the_time_does_not_fit_runs_what_fits_and_records_the_plan(tmp_path: Path) -> None:
    protocol = _protocol()
    root = await _searched(tmp_path, protocol)
    _timed(root, 10.0)  # a pass is priced at 12 s
    rec = await _again(root, protocol, 40)
    assert (rec["done"], rec["runs"], rec["asked"], rec["fewest"], rec["fit"]) == (True, 3, 4, 3, 3), rec
    assert set(_planned(root).values()) == {3}
    said = _fewer_runs(root, protocol)
    assert said.startswith("The experiment ran 3 runs per setting instead of the 4 the plan asked for. ")
    assert "as many as the time left after the search and its check fit" in said and "below" not in said
    # the time left fits one pass: FI's own two runs, and the words never say two fitted
    (root / osearch.AT_BEST_RECORD).unlink()
    rec = await _again(root, protocol, 15)
    assert (rec["done"], rec["runs"], rec["fit"]) == (True, 2, 1), rec
    said = paper_facts.fewer_runs_text(osearch.runs_short_of_plan(root, protocol))
    assert said == ("2 runs per setting instead of the 4 the plan asked for, below the plan's minimum of 3. Each setting "
                    "was run again at the best design found with 2 runs each, the fewest that give a spread between "
                    "runs. The 95% interval those runs give was not known before the run"), said
    assert "fit" not in said


@pytest.mark.asyncio
async def test_a_plan_count_below_the_searchs_own_runs_never_runs_fewer(tmp_path: Path) -> None:
    """2b: the search ran 3 runs per design; a plan asking for 2 gets 3, as before (a guard: FI never runs fewer)."""
    protocol = _protocol(plan=2, least=None, runs_per_evaluation=3)
    root = await _searched(tmp_path, protocol)
    _timed(root, 1.0, per=3)
    rec = await _again(root, protocol, 300)
    assert rec["done"] is True and rec["runs"] == 3, rec


@pytest.mark.asyncio
async def test_with_no_price_for_a_pass_the_rerun_runs_fis_own_count(tmp_path: Path) -> None:
    """2c: no wall time of the scan (a cluster job), or a timing record of another search: no price, so FI's own count."""
    protocol = _protocol()
    root = await _searched(tmp_path, protocol)
    for wall, key in ((None, None), (1.0, "another search")):
        (root / osearch.AT_BEST_RECORD).unlink(missing_ok=True)
        _timed(root, wall, key=key)
        rec = await _again(root, protocol, 300)
        assert rec["done"] is True and rec["runs"] == 2 and "fit" in rec and rec["fit"] is None, (wall, key, rec)


@pytest.mark.asyncio
async def test_a_rerun_held_to_the_searchs_own_runs_says_so_not_the_fewest(tmp_path: Path) -> None:
    """2d: the search ran 3 runs per design, the plan asks for 6, and the time left fits 2 passes: 3 runs, said as the
    search's own runs per design, not as the fewest that give a spread."""
    protocol = _protocol(plan=6, least=None, runs_per_evaluation=3)
    root = await _searched(tmp_path, protocol)
    _timed(root, 30.0, per=3)  # one run at each setting is priced at 12 s
    rec = await _again(root, protocol, 25)
    assert (rec["done"], rec["runs"], rec["asked"], rec["fit"]) == (True, 3, 6, 2), rec
    said = _fewer_runs(root, protocol)
    assert "with 3 runs each, as many as each design got in the search" in said, said
    assert "fewest" not in said and "fit" not in said


@pytest.mark.asyncio
async def test_a_search_with_several_runs_per_design_prices_one_run_not_one_design(tmp_path: Path) -> None:
    """2e: the scan ran 4 runs per design (12 runs at 3 settings in 40 s), the plan asks for 8, and 100 s are left. One run
    at each setting costs about 40 / 12 x 3 x 1.2 = 12 s, so the 8 runs fit; priced per design (48 s for what is 4 runs)
    the count came out 4 times too low, and the paper said that was all the time left fit."""
    protocol = _protocol(plan=8, least=None, runs_per_evaluation=4)
    root = await _searched(tmp_path, protocol)
    _timed(root, 40.0, per=4)
    rec = await _again(root, protocol, 100)
    assert (rec["done"], rec["runs"], rec["asked"], rec["fit"]) == (True, 8, 8, 8), rec
    assert rec["price_s"] == pytest.approx(12.0)
    assert set(_planned(root).values()) == {8}
    assert _fewer_runs(root, protocol) == "", "the plan's count ran: nothing to say"


@pytest.mark.asyncio
async def test_a_kept_rerun_is_not_run_again_when_the_time_left_differs(tmp_path: Path) -> None:
    """6: a finished 4-run pass, re-entered with a time left that fits only 2: kept, not run again or put back."""
    protocol = _protocol()
    root = await _searched(tmp_path, protocol)
    _timed(root, 1.0)
    rec = await _again(root, protocol, 300)
    assert rec["done"] is True and rec["runs"] == 4
    before = _count(root)
    again = await _again(root, protocol, 3)
    assert again == rec and _count(root) == before, "kept: no setting ran again"


@pytest.mark.asyncio
async def test_a_finished_pass_recorded_before_this_change_stays_kept(tmp_path: Path) -> None:
    """6b: a record whose hash is of ``{cells, seed, runs}`` (as FI wrote it before the plan's count was asked for) is
    kept, though this run would ask for the plan's count."""
    protocol = _protocol()
    root = await _searched(tmp_path, protocol)
    _timed(root, None)  # no price: the pass runs FI's own 2 runs, fewer than the 4 asked, as every stored pass did
    rec = await _again(root, protocol, 300)
    asked = osearch.settings_runs(protocol, {}, "run_trial")[1]
    assert rec["runs"] == 2 and rec["runs"] != asked, "the old record's runs differ from what this run asks for"
    scan = json.loads((root / optimise.SCAN_DIR / "trials.json").read_text(encoding="utf-8"))
    best = json.loads((root / optimise.BEST_PATH).read_text(encoding="utf-8"))
    cells, _rows, _why = osearch.at_best_plan(scan, best, optimise._plan.normalize(protocol["optimisation"])[0])
    old = {k: v for k, v in rec.items() if k not in ("asked", "fewest", "fit", "price_s", "left_s")}
    old["inputs"] = hashlib.sha256(json.dumps({"cells": cells, "seed": rec["seed"], "runs": rec["runs"]}, sort_keys=True,
                                              default=str).encode("utf-8")).hexdigest()
    (root / osearch.AT_BEST_RECORD).write_text(json.dumps(old, indent=1), encoding="utf-8")
    before = _count(root)
    again = await _again(root, protocol, 300)
    assert again == old and _count(root) == before, "a stored finished pass stays kept"


def test_the_price_and_the_count_of_a_pass() -> None:
    timing = {"key": "k", "wall_s": 50.0, "cells": 10, "trials": 10}
    assert osearch.rerun_price(timing, 4, "k") == pytest.approx(24.0), "the scan's wall time per setting x 1.2"
    assert osearch.rerun_price(timing, 4, "other") is None, "a timing record of another search"
    assert osearch.rerun_price({**timing, "wall_s": None}, 4, "k") is None, "no wall time"
    assert osearch.rerun_price(None, 4, "k") is None
    several = {"key": "k", "wall_s": 100.0, "cells": 3, "trials": 24}  # 8 runs at each of 3 settings
    assert osearch.rerun_price(several, 3, "k") == pytest.approx(15.0), "one run at each setting, not one design's 8"
    assert osearch.rerun_price({**several, "trials": None}, 3, "k") is None, "no count of the scan's runs: no price"
    assert osearch.rerun_price({**several, "trials": 2}, 3, "k") is None, "fewer runs than settings is no scan's record"
    assert osearch.rerun_count(2, 4, None) == 2, "no price: FI's own count"
    assert osearch.rerun_count(2, 4, 9) == 4 and osearch.rerun_count(2, 4, 3) == 3
    assert osearch.rerun_count(2, 4, 1) == 2 and osearch.rerun_count(3, 6, 2) == 3, "never fewer than FI's own count"
    assert osearch.settings_runs({"runs_per_setting": 4, "min_runs_per_setting": 3}, {}, "run_trial") == (2, 4, 3)
    assert osearch.settings_runs({"runs_per_setting": 2}, {"runs_per_evaluation": 3}, "run_trial") == (3, 3, None)
    assert osearch.settings_runs({"runs_per_setting": 4}, {}, "run_cell")[:2] == (1, 1), "no randomness: one run"


# ---- 3: the set-up figure ---------------------------------------------------------------------------------------------

FIGURE_PLAN = {
    "runs_per_setting": 4,
    "optimisation": {
        "objective": {"quantity": "cost_eur", "direction": "minimise", "unit": "EUR"},
        "design_variables": [{"name": "wall_mm", "low": 1, "high": 8, "unit": "mm"}],
        "fixed": {"ambient_C": 25},
        "grid": {"load_n": [1, 2, 3]},
    },
    "labels": {"wall_mm": "Wall thickness (mm)", "ambient_C": "Ambient temperature (C)", "cost_eur": "Material cost",
               "load_n": "Load (N)"},
    "metrics": [{"id": "cost_eur", "label": "Material cost", "role": "result"}],
}


def _lines(flow) -> list[str]:
    return [line for boxes in flow.columns.values() for b in boxes for line in b.lines]


def test_the_setup_figure_shows_the_runs_that_ran_beside_the_plans_count() -> None:
    plain, _ = setup_flow.build(FIGURE_PLAN)
    assert "Runs per setting: 4" in _lines(plain)
    ran, _ = setup_flow.build(FIGURE_PLAN, runs_ran=(1, 1))
    assert "Runs per setting: 1 (plan: 4)" in _lines(ran) and "Runs per setting: 4" not in _lines(ran)
    assert setup_flow.caption_of(ran).endswith(setup_flow.RUNS_RAN_SAYS)
    spread, _ = setup_flow.build(FIGURE_PLAN, runs_ran=(1, 2))
    assert "Runs per setting: 1 to 2 (plan: 4)" in _lines(spread)
    for same in ((4, 4), None):
        flow, _ = setup_flow.build(FIGURE_PLAN, runs_ran=same)
        assert flow == plain and setup_flow.caption_of(flow) == setup_flow.caption_of(plain), same
    no_count = {k: v for k, v in FIGURE_PLAN.items() if k != "runs_per_setting"}
    assert setup_flow.build(no_count, runs_ran=(2, 2))[0] == setup_flow.build(no_count)[0], "no plan count: no line"


def test_the_setup_figure_reads_the_runs_from_fis_ledger(tmp_path: Path) -> None:
    root = tmp_path / "quest"
    (root / ".fi").mkdir(parents=True)
    frozen_protocol.freeze(root, FIGURE_PLAN, approved_by="test", source="test")
    _ledger(root, {f"load_n={n},wall_mm=1": 1 for n in (1, 2, 3)})
    record = setup_flow.draw(root)
    entries = [e for b in record["boxes"] for e in b["entries"]]
    assert "Runs per setting: 1 (plan: 4)" in entries and record["ledger_sha256"]
    assert record["caption"].endswith(setup_flow.RUNS_RAN_SAYS)


# ---- 4, 5: the paper's item -------------------------------------------------------------------------------------------

def _ledger(root: Path, counts: dict[str, int], entry: str | None = None) -> None:
    """FI's trial ledger with ``counts`` runs at each setting; ``entry``: the function FI called, as its planned rows
    record it (``None``: a ledger that does not say)."""
    (root / "raw").mkdir(parents=True, exist_ok=True)
    lines = []
    for cell, n in counts.items():
        lines.append({"event": "planned", "cell": cell, "trials": n, **({"entry": entry} if entry else {})})
        lines += [{"event": "trial", "cell": cell, "trial": t, "status": "ok", "seed": 100 + t} for t in range(n)]
    (root / "raw" / "ledger.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")


CELLS = [{"load_n": n, "wall_mm": 1.0} for n in range(1, 7)]
BEST = {"wall_mm": 5.0}


def _key(cell: dict) -> str:
    from core.trial_runner import cell_key

    return cell_key(cell)


def _study(tmp_path: Path, rows: list[tuple[dict, str, str, bool, int]], rec: dict | None, plan: int = 4,
           least: int | None = 3, search: bool = True, entry: str | None = None) -> tuple[Path, dict]:
    """A stored search study: its plan, FI's ledger (each setting's runs) and FI's record of the pass at the best design
    (``rows``: cell, at, why, named, runs in the ledger)."""
    root = tmp_path / "study"
    (root / ".fi" / "optimisation").mkdir(parents=True)
    protocol = {**{k: v for k, v in FIGURE_PLAN.items() if k != "runs_per_setting"}, "runs_per_setting": plan,
                **({"min_runs_per_setting": least} if least is not None else {})}
    if not search:
        protocol = {k: v for k, v in protocol.items() if k != "optimisation"}
        protocol["grid"] = {"load_n": [1, 2, 3, 4, 5, 6]}
    frozen_protocol.freeze(root, protocol, approved_by="test", source="test")
    _ledger(root, {_key(c): n for c, _at, _why, _named, n in rows}, entry)
    if rec is not None:
        rec = {"schema": osearch.AT_BEST_SCHEMA, "seed": 1, "runs": 2, **rec}
        if rec.get("done"):
            rec["rows"] = [{"cell": c, "alternative": {}, "design": {"wall_mm": c["wall_mm"]}, "at": at,
                            **({"named": True} if named else {}), **({"why": why} if why else {})}
                           for c, at, why, named, _n in rows]
            rec["settings"] = len(rows)
        (root / osearch.AT_BEST_RECORD).write_text(json.dumps(rec), encoding="utf-8")
    return root, protocol


def _at(cell: dict, design: dict | None = None) -> dict:
    return {**cell, **(design or {})}


def test_a_search_study_below_the_plans_minimum_says_so_in_the_paper(tmp_path: Path) -> None:
    root, protocol = _study(tmp_path, [(c, "start", "", False, 1) for c in CELLS],
                            {"done": False, "why": "no time was left after the search and its check"})
    assert _fewer_runs(root, protocol) == (
        "The experiment ran 1 run per setting instead of the 4 the plan asked for, below the plan's minimum of 3. The "
        "settings were not run again at the best design found (no time was left after the search and its check); each "
        "setting was run once, as in the search's coarse scan. One run per setting gives no spread between runs.")


def test_settings_not_searched_are_said_at_the_starting_design_with_the_ledgers_runs(tmp_path: Path) -> None:
    """4b: one alternative searched, the others not; every setting has 2 runs in the ledger. None of them is the scan's
    rows kept, and the sentence never says so."""
    why = "it was not searched: " + osearch.NOT_SEARCHED_BECAUSE
    rows = [(_at(CELLS[0], BEST), "best", "", False, 2)] + [(c, "start", why, False, 2) for c in CELLS[1:]]
    root, protocol = _study(tmp_path, rows, {"done": True})
    said = _fewer_runs(root, protocol)
    assert said == ("The experiment ran 2 runs per setting instead of the 4 the plan asked for, below the plan's minimum "
                    "of 3. 1 of the 6 settings was run again at the best design found with 2 runs; 5 are at the "
                    f"starting design ({why}), with 2 runs each. The 95% interval those runs give was not known before "
                    "the run."), said
    assert "kept" not in said and "FI" not in said.split()


def test_settings_put_back_to_the_starting_design_say_their_own_runs(tmp_path: Path) -> None:
    """4c: two settings put back to the scan's rows (1 run each): the group says 1 run, and that 1 run has no spread."""
    rows = ([(_at(c, BEST), "best", "", False, 2) for c in CELLS[:4]]
            + [(c, "start", osearch.WORSE_THAN_START, False, 1) for c in CELLS[4:]])
    root, protocol = _study(tmp_path, rows, {"done": True})
    assert _fewer_runs(root, protocol) == (
        "The experiment ran 1 to 2 runs per setting instead of the 4 the plan asked for, below the plan's minimum of 3. "
        "4 of the 6 settings were run again at the best design found with 2 runs each; 2 are at the starting design "
        f"({osearch.WORSE_THAN_START}), with 1 run each. A setting with 1 run has no spread between runs.")


def test_a_put_back_setting_is_said_at_the_starting_design_when_the_scan_ran_as_many_runs(tmp_path: Path) -> None:
    """4d: the scan ran 2 runs per design, as many as the pass: a count below the pass's would find no setting put back;
    FI's record of which design each setting is at still says the starting design."""
    rows = ([(_at(c, BEST), "best", "", False, 2) for c in CELLS[:4]]
            + [(c, "start", osearch.WORSE_THAN_START, False, 2) for c in CELLS[4:]])
    root, protocol = _study(tmp_path, rows, {"done": True})
    said = _fewer_runs(root, protocol)
    assert (f"4 of the 6 settings were run again at the best design found with 2 runs each; 2 are at the starting design "
            f"({osearch.WORSE_THAN_START}), with 2 runs each. The 95% interval") in said, said


def test_settings_at_a_design_the_plan_names_are_said_so(tmp_path: Path) -> None:
    """4e: the settings of the reported design's alternative are at a design the plan names."""
    rows = ([(_at(c, BEST), "best", "", False, 2) for c in CELLS[:3]]
            + [(_at(c, {"wall_mm": 2.0}), "best", "", True, 2) for c in CELLS[3:]])
    root, protocol = _study(tmp_path, rows, {"done": True})
    said = _fewer_runs(root, protocol)
    assert ("3 of the 6 settings were run again at the best design found with 2 runs each; 3 are at the design "
            "reported, one the plan names, with 2 runs each.") in said, said


def test_no_item_without_a_shortfall_or_outside_a_search_study(tmp_path: Path) -> None:
    rows = [(c, "start", "", False, 1) for c in CELLS]
    not_run = {"done": False, "why": "no time was left after the search and its check"}
    root, protocol = _study(tmp_path / "met", [(c, "start", "", False, 4) for c in CELLS], not_run)
    assert _fewer_runs(root, protocol) == "", "the ledger holds the plan's count"
    root, protocol = _study(tmp_path / "grid", rows, None, search=False)
    assert _fewer_runs(root, protocol) == "", "a grid study says it only through FI's record of a cut"
    root, protocol = _study(tmp_path / "none", rows, not_run)
    protocol = {k: v for k, v in protocol.items() if k not in ("runs_per_setting", "min_runs_per_setting")}
    assert osearch.runs_short_of_plan(root, protocol) is None, "no plan count"


def test_a_search_study_with_no_randomness_has_no_fewer_runs_item(tmp_path: Path) -> None:
    """4f: a simulation with no randomness (FI called ``run_cell``, once per setting): the plan's count is not one such a
    run can miss (core/run_manifest.py ``once_per_setting``), so no "fewer runs" item, as for a grid study run that way.
    The same ledger from ``run_trial``, or from a ledger that does not say which function ran, keeps its item."""
    rows = [(c, "start", "", False, 1) for c in CELLS]
    not_run = {"done": False, "why": "no time was left after the search and its check"}
    root, protocol = _study(tmp_path / "cell", rows, not_run, entry="run_cell")
    assert _fewer_runs(root, protocol) == "", "no randomness: one run per setting is every run there is"
    for entry in ("run_trial", None):
        root, protocol = _study(tmp_path / str(entry), rows, not_run, entry=entry)
        assert _fewer_runs(root, protocol).startswith("The experiment ran 1 run per setting instead of the 4"), entry


def test_settings_at_a_design_the_plan_names_alone_are_said_with_every_count(tmp_path: Path) -> None:
    """4g: no setting at the best design found. Every setting at a design the plan names: the reason the pass's runs were
    fewer is said of them, with its comma. A named group first: it says how many of the settings it holds."""
    named = [(_at(c, {"wall_mm": 2.0}), "best", "", True, 3) for c in CELLS]
    root, protocol = _study(tmp_path / "one", named, {"done": True, "runs": 3, "asked": 4, "fit": 3})
    assert ("Each setting was run again at the design reported, one the plan names, with 3 runs each, as many as the "
            "time left after the search and its check fit.") in _fewer_runs(root, protocol)
    why = "it was not searched: " + osearch.NOT_SEARCHED_BECAUSE
    rows = named[:3] + [(c, "start", why, False, 3) for c in CELLS[3:]]
    root, protocol = _study(tmp_path / "two", rows, {"done": True, "runs": 3, "asked": 4, "fit": 3})
    said = _fewer_runs(root, protocol)
    assert ("3 of the 6 settings are at the design reported, one the plan names, with 3 runs each, as many as the time "
            f"left after the search and its check fit; 3 are at the starting design ({why}), with 3 runs each.") in said, said


def test_a_grid_cut_keeps_its_sentence_and_says_1_run_plainly() -> None:
    """5: FI's record of a cut (``reduced``) gives the same sentence at 2 runs or more; at 1 run it says "1 run" and that
    one run gives no spread."""
    two = {"from": {"runs_per_setting": 4}, "to": {"runs_per_setting": 2}, "plan_minimum": 3,
           "below_plan_minimum": True}
    assert paper_facts.fewer_runs_text(two) == (
        "2 runs per setting instead of the 4 the plan asked for (so that the run fits the time limit for one run), "
        "below the plan's minimum of 3; the 95% interval those runs give was not known before the run")
    one = {**two, "to": {"runs_per_setting": 1}}
    assert paper_facts.fewer_runs_text(one) == (
        "1 run per setting instead of the 4 the plan asked for (so that the run fits the time limit for one run), "
        "below the plan's minimum of 3; one run per setting gives no spread between runs")


def test_a_reason_a_setting_is_at_the_starting_design_has_no_parentheses_of_its_own() -> None:
    """The paper puts the reason in parentheses ("at the starting design (<why>)"), so FI's own reason for an alternative
    no search fitted, which the pass at the best design records for its settings, carries none itself."""
    block = _block()
    first = {"starts": 2, "per_start": 4, "method_requested": "bounded_local", "method_used": "bounded_local",
             "method_why": "", "seed": 0}
    out = osearch._left_out(block, first, 1, small={"evaluations": 12, "least": 60})
    assert "fewer than the 60" in out["not_searched"] and "(" not in out["not_searched"], out["not_searched"]


# ---- 7: a rerun of the delivered study has time for the pass at the best design ------------------------------------------


def test_a_rerun_of_the_study_is_allowed_the_time_of_its_pass_at_the_best_design(tmp_path: Path) -> None:
    """7: the delivered ``run.py`` runs the scan, every evaluation and the pass at the best design one after another. The
    scan's settings took 1000 s and the evaluations 300 s; the pass, 5000 s (5 runs at each setting). The rerun needs
    about 6300 s, so it is allowed more than that; a pass FI recorded no time for adds nothing, as before."""
    from core import rerun_check

    (tmp_path / ".fi" / "optimisation").mkdir(parents=True)
    (tmp_path / ".fi" / "run_facts.json").write_text(json.dumps({"trials_run": {
        "key": "k", "wall_s": 400.0, "cells": 10, "trials": 10, "settings_s": 1000.0, "evaluations": 50,
        "evaluations_s": 300.0}}), encoding="utf-8")
    alone = rerun_check.time_allowed(tmp_path)
    assert alone == pytest.approx(1.5 * 3 * 1300)
    record = tmp_path / osearch.AT_BEST_RECORD
    record.write_text(json.dumps({"done": True, "runs": 5, "seed": 1}), encoding="utf-8")
    assert rerun_check.time_allowed(tmp_path) == pytest.approx(alone), "no time recorded for the pass: as before"
    record.write_text(json.dumps({"done": True, "runs": 5, "seed": 1, "settings_s": 5000.0}), encoding="utf-8")
    allowed = rerun_check.time_allowed(tmp_path)
    assert allowed == pytest.approx(1.5 * 3 * 6300) and allowed > 6300
    record.write_text(json.dumps({"done": False, "why": "x", "settings_s": 5000.0}), encoding="utf-8")
    assert rerun_check.time_allowed(tmp_path) == pytest.approx(alone), "a pass that did not finish is not rerun"


@pytest.mark.asyncio
async def test_the_pass_at_the_best_design_records_its_own_time(tmp_path: Path) -> None:
    """7b: the pass keeps its settings' process times added up, which the rerun's time allowed reads."""
    protocol = _protocol()
    root = await _searched(tmp_path, protocol)
    _timed(root, 1.0)
    rec = await _again(root, protocol, 300)
    assert rec["done"] is True and isinstance(rec.get("settings_s"), float) and rec["settings_s"] > 0, rec


def test_the_pass_count_is_unchanged_by_keeping_a_short_pass() -> None:
    """Known negative: the count a pass asks for is FI's floor when the price fits fewer (keeping finished runs changes
    which runs are kept, not how many are asked for)."""
    assert osearch.rerun_count(2, 6, 1) == 2 and osearch.rerun_count(2, 6, 0) == 2


def test_the_fewer_runs_item_reads_the_runs_a_short_pass_kept(tmp_path: Path) -> None:
    """A pass the time cut short at one setting: the "fewer runs" item and the run counts read the runs that ran (1 to 2),
    not the runs planned (2 everywhere)."""
    from core import disclosure, trial_runner

    root = tmp_path / "quest"
    (root / "raw").mkdir(parents=True)
    rows = []
    for cell, kept in (("scale=1", 2), ("scale=2", 1), ("scale=3", 2)):
        rows.append({"event": "planned", "run_id": "", "cell": cell, "trials": 2, "entry": "run_trial"})
        for t in range(2):
            rows.append({"event": "trial", "run_id": "", "cell": cell, "trial": t, "seed": t,
                         "status": "ok" if t < kept else "failed",
                         **({} if t < kept else {"reason": trial_runner.OUT_OF_TIME})})
    (root / "raw" / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert disclosure.runs_each_setting(root) == {"scale=1": 2, "scale=2": 1, "scale=3": 2}
    short = osearch.runs_short_of_plan(root, {"runs_per_setting": 2, "optimisation": _block(grid=GRID)})
    assert short is not None and short["to"] == {"runs_per_setting": 1, "most": 2}, short
    # with FI's record of the short pass, the item carries the pass's own why of the runs the time cut off
    rows = [{"cell": {"scale": s}, "alternative": {}, "design": {}, "at": "best"} for s in (1, 2, 3)]
    (root / osearch.AT_BEST_RECORD).parent.mkdir(parents=True, exist_ok=True)
    (root / osearch.AT_BEST_RECORD).write_text(json.dumps({
        "done": True, "runs": 2, "asked": 2, "fit": 1, "rows": rows,
        "why": "the time left cut off the second run at 1 of the 3 settings"}), encoding="utf-8")
    short = osearch.runs_short_of_plan(root, {"runs_per_setting": 2, "optimisation": _block(grid=GRID)})
    assert short["case"] == "ran" and short["why"] == "the time left cut off the second run at 1 of the 3 settings", short



def test_a_group_the_time_cut_short_is_not_given_the_reason_of_the_count_asked() -> None:
    """The pass asked for 2 runs (the fewest that give a spread) and the time cut one setting to 1: the group's runs are a
    range, and the reason of the count asked is not said of it; a group with one count keeps it (known negative)."""
    short = {"limit": "search", "from": {"runs_per_setting": 4}, "to": {"runs_per_setting": 1, "most": 2}, "settings": 3,
             "case": "ran", "runs": 2, "asked": 4, "fit": 1,
             "groups": [{"at": "best", "why": "", "settings": 3, "fewest": 1, "most": 2}]}
    said = paper_facts.fewer_runs_text(short)
    assert "with 1 to 2 runs" in said and "the fewest that give a spread" not in said, said
    # the pass's own why of the range is said in its place (the review: no reason at all was given for the 1-run settings)
    cut = {**short, "why": "the time left cut off the second run at 1 of the 3 settings"}
    assert ("each setting was run again at the best design found with 1 to 2 runs (the time left cut off the second run "
            "at 1 of the 3 settings)") in paper_facts.fewer_runs_text(cut).lower(), paper_facts.fewer_runs_text(cut)
    whole = {**short, "to": {"runs_per_setting": 2, "most": 2},
             "groups": [{"at": "best", "why": "", "settings": 3, "fewest": 2, "most": 2}]}
    assert "with 2 runs each, the fewest that give a spread between runs" in paper_facts.fewer_runs_text(whole)
