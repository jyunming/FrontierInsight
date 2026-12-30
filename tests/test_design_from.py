"""Each row of a search study's trial record says which design it ran at, and FI words its labels from that record.

core/optimise_search.py ``design_from`` stamps every entry of ``raw/trials.json`` (and every line of ``raw/ledger.jsonl``)
with ``design_from``: ``start`` (the starting design, and why), ``best`` (the best design found for its alternative),
``scanned`` (the coarse scan maps the design itself) or ``code`` (the code read none of the design variables FI passed in).
The labels FI composes (the asked-results table, the per-setting tables, a value's tail, an FI-drawn figure's labels and a
free figure's caption) take their words from it; FI's design words are added after the plan's name of the result, which is
kept as the plan wrote it. Neutral toy simulations."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from core import optimise
from core import optimise_search as osearch
from core import paper_values as pv
from core import results_by_setting
from tests.test_analysis_figures import frame5  # noqa: F401 -- the frame of the drawing calls, a fixture
from tests.test_optimise_runner import LocalExecutor, _block, _quest

ANALYSIS = ("import json, os\nbest = json.load(open(os.environ['FI_BEST_DESIGN']))\n"
            "print('RESULT_JSON: ' + json.dumps({'best_f': best['best']['objective']}))\n")
METRICS = [{"id": "f", "kind": "mean", "label": "Smallest cost found", "estimand": "the cost of the design", "unit": "run"},
           {"id": "g", "kind": "mean", "label": "Load sum", "estimand": "x plus y", "unit": "run"}]


def _protocol(**changes) -> dict:
    return {"optimisation": _block(evaluation_budget={"starts": 2, "per_start": 20}, **changes), "metrics": METRICS}


def _top(path: Path) -> list[dict]:
    return [c for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c.get("level") is None]


async def _execute(tmp_path: Path, **changes) -> tuple[Path, dict]:
    root = _quest(tmp_path)
    (root / "code" / "experiment.py").write_text(ANALYSIS, encoding="utf-8")
    runner = optimise.OptimisationRunner(LocalExecutor(), quest_root=root, protocol=_protocol(**changes),
                                         simulate=root / "code" / "simulate.py", analysis=root / "code" / "experiment.py")
    result = await runner.execute([sys.executable, str(root / "code" / "experiment.py")], cwd=root, timeout_s=300)
    assert result.returncode == 0, result.stderr
    return root, json.loads((root / osearch.AT_BEST_RECORD).read_text(encoding="utf-8"))


# --- the field and its precedence (pure) -------------------------------------------------------------------------------

BLOCK = _block(fixed={"scale": 1.0, "shape": "cup"}, grid={"shape": ["cup", "mug"]})
START = {"x": 0.0, "y": 0.0}
BEST = {"x": 2.0, "y": -1.0}


def _summary(design: dict, never_read=None) -> dict:
    cells = []
    for s in ("cup", "mug"):
        cell = {"scale": 1.0, "mesh": 0.5, "shape": s, **design}
        key = ",".join(f"{k}={v}" for k, v in cell.items())
        cells.append({"key": key, "cell": cell, "level": None, "metrics": {"f": {"values": [1.0]}}})
        cells.append({"key": key + ",K=3", "cell": {**cell, "K": 3}, "level": {"K": 3}, "metrics": {}})
    return {"schema": "fi.trials/v1", "cells": cells, **({"never_read": never_read} if never_read else {})}


def _by_shape(summary: dict) -> dict:
    return {c["cell"]["shape"]: c[osearch.DESIGN_FROM] for c in summary["cells"] if c.get("level") is None}


def test_a_row_at_the_best_design_and_one_put_back_to_the_start_each_say_so() -> None:
    rows = [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": "cup", **BEST}, "alternative": {"shape": "cup"}, "at": "best"},
            {"cell": {"scale": 1.0, "mesh": 0.5, "shape": "mug", **START}, "alternative": {"shape": "mug"}, "at": "start",
             "why": osearch.WORSE_THAN_START}]
    summary = {"cells": [_summary(BEST)["cells"][0], _summary(BEST)["cells"][1], *_summary(START)["cells"][2:]]}
    out = osearch.design_from(summary, {"done": True, "rows": rows}, BLOCK, results=["f"])
    got = _by_shape(out)
    assert got["cup"]["at"] == "best" and got["cup"]["alternative"] == {"shape": "cup"}
    assert got["cup"]["says"] == "at the best design found for shape = cup"
    assert got["mug"]["at"] == "start" and got["mug"]["why"] == osearch.WORSE_THAN_START
    assert got["mug"]["says"] == f"at the starting design ({osearch.WORSE_THAN_START})"
    assert got["cup"]["results"] == ["f"]
    subs = [c for c in out["cells"] if c.get("level")]
    assert [c[osearch.DESIGN_FROM]["at"] for c in subs] == ["best", "start"], "a per-value record takes its setting's"
    assert "design_from" not in summary["cells"][0], "pure: the record given is not changed"


def test_a_pass_that_did_not_finish_leaves_every_row_at_the_start_with_its_reason() -> None:
    out = osearch.design_from(_summary(START), {"done": False, "why": "no time was left after the search and its check"},
                              BLOCK, results=["f"])
    for entry in _by_shape(out).values():
        assert entry["at"] == "start" and entry["why"] == "no time was left after the search and its check"
        assert entry["says"] == "at the starting design (no time was left after the search and its check)"


def test_a_scan_that_maps_the_design_itself_is_scanned_and_adds_no_words() -> None:
    summary = _summary(START)
    summary["cells"][2]["cell"]["x"] = 3.0  # the scan moves a design variable: it maps the design
    out = osearch.design_from(summary, None, BLOCK, results=["f"])
    assert {e["at"] for e in _by_shape(out).values()} == {"scanned"}
    assert {e["says"] for e in _by_shape(out).values()} == {""}


def test_code_that_reads_none_of_the_design_variables_outranks_the_record_of_the_pass() -> None:
    """The pass at the best design ran, and its record says every row is at the best design; FI's record of what the
    code read says the code never read a design variable, so no row is at any design FI passed in."""
    rows = [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **BEST}, "alternative": {"shape": s}, "at": "best"}
            for s in ("cup", "mug")]
    out = osearch.design_from(_summary(BEST, never_read=["x", "y"]), {"done": True, "rows": rows}, BLOCK, results=["f"])
    assert {e["at"] for e in _by_shape(out).values()} == {"code"} and {e["says"] for e in _by_shape(out).values()} == {""}
    # known negative: one design variable read is enough for the record of the pass to stand
    kept = osearch.design_from(_summary(BEST, never_read=["x"]), {"done": True, "rows": rows}, BLOCK, results=["f"])
    assert {e["at"] for e in _by_shape(kept).values()} == {"best"}


def test_the_words_for_a_mixed_set_and_the_short_value_tail() -> None:
    start = {"at": "start", "why": "it was not searched"}
    best = {"at": "best", "alternative": {"shape": "cup"}}
    assert osearch.design_says([best, best, start]) == "best design found at 2 settings, starting design at 1"
    assert osearch.design_says([{"at": "scanned"}, {"at": "code"}]) == ""
    # a row at the start whose record gives no reason ran as the coarse scan ran it (not "not searched": the search ran)
    assert osearch.design_says([{"at": "start"}]) == "at the starting design (as the coarse scan ran it)"
    assert osearch.design_tail([start, start]) == ", at the starting design"
    assert osearch.design_tail([best, start]) == ", at the starting design at some settings"
    assert osearch.design_tail([best]) == "" and osearch.design_tail([]) == ""


def test_rows_at_the_design_the_check_reported_are_labelled_the_design_reported() -> None:
    """A row the pass ran at the design FI's check reported (``check_kept``) carries that into its stamp, and the label
    words say "the design reported", as for a design the plan names; a row at the search's own best is unchanged."""
    rows = [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": "cup", **BEST}, "alternative": {"shape": "cup"}, "at": "best",
             "check_kept": True},
            {"cell": {"scale": 1.0, "mesh": 0.5, "shape": "mug", **BEST}, "alternative": {"shape": "mug"}, "at": "best"}]
    got = _by_shape(osearch.design_from(_summary(BEST), {"done": True, "rows": rows}, BLOCK, results=["f"]))
    assert got["cup"].get("check_kept") is True and "named" not in got["cup"]
    assert got["cup"]["says"] == "at the design reported for shape = cup"
    assert "check_kept" not in got["mug"] and got["mug"]["says"] == "at the best design found for shape = mug"
    kept = {"at": "best", "alternative": {"shape": "cup"}, "check_kept": True}
    own = {"at": "best", "alternative": {"shape": "mug"}}
    named = {"at": "best", "alternative": {"shape": "cup"}, "named": True}
    assert osearch.design_says([kept, kept]) == "at the design reported for shape = cup"
    assert osearch.design_says([own, own]) == "at the best design found for shape = mug"
    assert osearch.design_says([named]) == "at the design reported (one the plan names) for shape = cup"


def test_a_label_over_rows_at_the_design_reported_and_at_an_alternatives_own_best_says_which_is_which() -> None:
    """Rows at the design FI's check reported mixed with rows at another alternative's own best, or with rows put back
    at the start: the words are true of every row (never "the design reported" for a row at an alternative's own best,
    never "best design found" for a row at the design reported); the words for rows of one kind are unchanged."""
    kept = {"at": "best", "alternative": {"shape": "cup"}, "check_kept": True}
    own = {"at": "best", "alternative": {"shape": "mug"}}
    other = {"at": "best", "alternative": {"shape": "bowl"}}
    named = {"at": "best", "alternative": {"shape": "cup"}, "named": True}
    start = {"at": "start", "why": "it was not searched"}
    both = "at the design reported for shape = cup and at the best design found for the others"
    assert osearch.design_says([kept, own]) == both
    assert osearch.design_says([kept, own, other]) == both
    assert osearch.design_says([named, own]) == both
    # rows at the design reported in two alternatives (one follows the other's results): no single name, still true
    sibling = {"at": "best", "alternative": {"shape": "bowl"}, "check_kept": True}
    assert osearch.design_says([kept, sibling, own]) == "at the design reported or the best design found, by alternative"
    assert osearch.design_says([kept, start]) == "design reported at 1 setting, starting design at 1"
    assert osearch.design_says([named, kept, start, start]) == "design reported at 2 settings, starting design at 2"
    assert osearch.design_says([kept, own, start]) == ("design reported or best design found at 2 settings, starting "
                                                       "design at 1")
    # known negatives: one kind of row only, or no row at the design reported: the words as they were.
    assert osearch.design_says([own, other]) == "at the best design found for each setting's alternative"
    assert osearch.design_says([own, own, start]) == "best design found at 2 settings, starting design at 1"
    assert osearch.design_says([kept, sibling]) == "at the design reported for each setting's alternative"
    assert osearch.design_says([named, named]) == "at the design reported (one the plan names) for shape = cup"


def test_the_design_reported_is_read_from_the_checks_record_in_either_shape() -> None:
    """``reported_design``: the design FI's check reported when it is not the search's own pick, read from the check's
    full record (``needs/OPTIMUM_CHECK.json``) or from its summary in ``results/best_design.json``; a design the plan
    names is tested first, so a named design that replaced the pick is ``named``."""
    other = {"x": 1.0, "y": 0.5}
    for kept in ({"best": {"design": other, "replaces_search_best": True}},
                 {"design": other, "replaces_search_best": True}):
        assert osearch.reported_design(kept) == (other, "check")
    for named in ({"best": {"design": other, "reference": True, "replaces_search_best": True}},
                  {"design": other, "reference": True, "replaces_search_best": True},
                  {"design": other, "reference": True}):
        assert osearch.reported_design(named) == (other, "named")
    got, _how = osearch.reported_design({"design": other, "replaces_search_best": True})
    got["x"] = 9.0
    assert other == {"x": 1.0, "y": 0.5}, "a copy, not the record's own dict"
    # known negatives: the check kept the search's pick, gave no design, or there is no check
    for none in ({"best": {"design": other, "replaces_search_best": False}}, {"design": other},
                 {"replaces_search_best": True}, {"best": None, "design": None}, {}, None, "text"):
        assert osearch.reported_design(none) == (None, None), none


# --- the writers ---------------------------------------------------------------------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.asyncio
async def test_the_pass_at_the_best_design_stamps_the_trial_record_and_its_ledger(tmp_path: Path) -> None:
    root, rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0]})
    assert rec["done"] is True
    top = _top(root / "raw" / "trials.json")
    assert {c[osearch.DESIGN_FROM]["at"] for c in top} == {"best"}
    assert all(c[osearch.DESIGN_FROM]["results"] == ["f", "g"] for c in top)
    assert rec["trials_sha256"] == _sha(root / "raw" / "trials.json"), "the record's hash is of the stamped file"
    lines = [json.loads(x) for x in (root / "raw" / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert lines and all(line[osearch.DESIGN_FROM]["at"] == "best" for line in lines if line.get("cell"))
    # the scan's own copy is the scan, stamped when it ran: every row at the starting design
    scan = _top(root / optimise.SCAN_DIR / "trials.json")
    assert {c[osearch.DESIGN_FROM]["at"] for c in scan} == {"start"}


@pytest.mark.asyncio
async def test_every_early_exit_of_the_pass_stamps_the_rows_at_the_start(tmp_path: Path) -> None:
    root, _rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0]})
    protocol = _protocol(grid={"scale": [1.0, 2.0]})
    (root / osearch.AT_BEST_RECORD).unlink()  # no earlier pass to keep
    out = await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                     timeout_s=0)
    assert out["done"] is False
    top = _top(root / "raw" / "trials.json")
    assert {c[osearch.DESIGN_FROM]["at"] for c in top} == {"start"}
    assert {c[osearch.DESIGN_FROM]["why"] for c in top} == {"no time was left after the search and its check"}
    assert all(c["cell"]["x"] == 0.0 for c in top), "the scan's rows were put back"


@pytest.mark.asyncio
async def test_a_kept_pass_stamps_an_older_unstamped_record_and_stays_kept(tmp_path: Path) -> None:
    from tests.test_optimise_runner import _count

    root, rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0]})
    path = root / "raw" / "trials.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    for c in old["cells"]:
        c.pop(osearch.DESIGN_FROM, None)
    path.write_text(json.dumps(old, indent=2), encoding="utf-8")
    (root / osearch.AT_BEST_RECORD).write_text(json.dumps({**rec, "trials_sha256": _sha(path)}), encoding="utf-8")
    before = _count(root)
    protocol = _protocol(grid={"scale": [1.0, 2.0]})
    kept = await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                      timeout_s=300)
    assert _count(root) == before, "kept: no setting ran again"
    assert {c[osearch.DESIGN_FROM]["at"] for c in _top(path)} == {"best"}
    assert kept["trials_sha256"] == _sha(path)
    again = await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                       timeout_s=300)
    assert _count(root) == before and again["trials_sha256"] == _sha(path), "still kept the next time"


@pytest.mark.asyncio
async def test_a_scan_that_maps_the_design_stamps_the_same_rows_in_its_copy_and_in_raw(tmp_path: Path) -> None:
    root, rec = await _execute(tmp_path, grid={"x": [-2.0, 1.0]})
    assert rec["done"] is False
    assert (root / "raw" / "trials.json").read_bytes() == (root / optimise.SCAN_DIR / "trials.json").read_bytes()
    assert {c[osearch.DESIGN_FROM]["at"] for c in _top(root / "raw" / "trials.json")} == {"scanned"}


@pytest.mark.asyncio
async def test_code_run_py_stamps_its_rows_as_fi_did(tmp_path: Path) -> None:
    import subprocess

    from core import code_project

    root, rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0]})
    assert rec["done"] is True
    code_project.refresh(root, protocol=_protocol(grid={"scale": [1.0, 2.0]}))
    done = subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    ours = {c["key"]: c[osearch.DESIGN_FROM] for c in _top(root / "raw" / "trials.json")}
    theirs = {c["key"]: c[osearch.DESIGN_FROM] for c in _top(root / "run_output" / "raw" / "trials.json")}
    assert theirs == ours


def test_only_a_search_stamps_its_rows() -> None:
    """The small run, the rerun check and a measurement's trial runner write no ``design_from``: a missing field means the
    record is not a search study's."""
    from core import trial_runner

    root = Path(__file__).resolve().parents[1] / "core"
    stampers = {p.name for p in root.glob("*.py") if "design_from(" in p.read_text(encoding="utf-8")}
    assert stampers <= {"optimise_search.py", "optimise.py", "code_project.py", "analysis_figures.py"}, stampers
    assert "design_from" not in json.dumps(trial_runner.summary_of([]))


# --- the readers ---------------------------------------------------------------------------------------------------------


def _cells(at: list[str], results=("f",)) -> list[dict]:
    out = []
    for n, where in enumerate(at, start=1):
        entry = {"at": where, **({"why": "no time was left"} if where == "start" else {}),
                 **({"alternative": {"shape": "cup"}} if where == "best" else {}), "results": list(results)}
        entry["says"] = osearch.design_says([entry])
        out.append({"cell": {"scale": n}, "key": f"scale={n}", "planned": 1, "ok": 1, "failed": 0,
                    "metrics": {"f": {"values": [0.5 * n]}, "g": {"values": [1.0 * n]}}, osearch.DESIGN_FROM: entry})
    return out


def test_a_value_at_the_starting_design_says_so_after_the_value() -> None:
    rec = pv.Records(cells=_cells(["start", "start", "start"]))
    assert pv.resolve("f:mean @ scale=all", rec).text.endswith(
        "(mean over 3 settings, one run each), at the starting design")
    assert pv.resolve("f:mean @ scale=each | max", rec).text.endswith(", at the starting design")
    assert not pv.resolve("g:mean @ scale=all", rec).text.endswith("starting design"), "not a result the search watches"
    assert not pv.resolve("f:mean @ scale=all", rec).bare.endswith("design"), "the bare value carries no words"
    # known negatives: rows at the best design, and code that read no design variable, keep the value as it was
    for at in ("best", "code"):
        assert pv.resolve("f:mean @ scale=all", pv.Records(cells=_cells([at] * 3))).text.endswith("one run each)")


def test_the_asked_results_label_and_the_per_setting_tables_take_the_record_words() -> None:
    from core import asked_results

    protocol = {"grid": {"scale": [1, 2, 3]}, "metrics": METRICS}
    rec = pv.from_cells(_cells(["start"] * 3), protocol)
    text = asked_results.table(rec, [{"metric": "f", "name": "the cost"}], protocol)
    assert "| Smallest cost found, at the starting design (no time was left) |" in text
    best = pv.from_cells(_cells(["best"] * 3), protocol)
    assert "| Smallest cost found, at the best design found for shape = cup |" in asked_results.table(
        best, [{"metric": "f", "name": "the cost"}], protocol)
    for at in ("code", "scanned"):
        plain = asked_results.table(pv.from_cells(_cells([at] * 3), protocol), [{"metric": "f", "name": "the cost"}], protocol)
        assert "| Smallest cost found |" in plain, "the plan's label stands"

    from core import trial_table

    built = results_by_setting.build(trial_table.summaries(_cells(["best", "best", "start"])), protocol, {})
    table = next(t for t in built.tables if t.value == "f")
    assert "best design found at 2 settings, starting design at 1" in table.paper_caption
    assert "Design" in table.columns and table.rows[2][table.columns.index("Design")].startswith("at the starting design")
    assert {r["design_from"] for r in built.rows if r["value"] == "f"} == {"best", "start"}
    # a setting of the study named ``design`` keeps its own column in the CSV
    axis = [{**c, "cell": {**c["cell"], "design": "plain"}} for c in _cells(["start"] * 3)]
    csv_rows = results_by_setting.build(trial_table.summaries(axis), protocol, {}).rows
    assert {r["design"] for r in csv_rows} == {"plain"} and {r["design_from"] for r in csv_rows} == {"start"}
    g = next(t for t in built.tables if t.value == "g")
    assert "starting design" not in g.paper_caption and "Design" not in g.columns
    plain = results_by_setting.build(trial_table.summaries(_cells(["code"] * 3)), protocol, {})
    assert all("Design" not in t.columns and "design" not in t.paper_caption for t in plain.tables)


def test_an_fi_drawn_figure_labels_a_watched_result_with_the_record_words() -> None:
    from core import analysis_figures

    class Table:  # the frame's table as _plan_for reads it: FI's record of the trials, its cells as they are
        def __init__(self, cells):
            self._cells = cells

        def keys(self):
            return [c["key"] for c in self._cells]

        def setting(self, key):
            return next(c["cell"] for c in self._cells if c["key"] == key)

    table = Table(_cells(["start"] * 3))
    plan = analysis_figures._plan_for({"result_labels": {"f": "Smallest cost found", "g": "Load sum"}}, None, table)
    assert plan["labels"]["f"] == "Smallest cost found", "the calls draw under the plan's label; the words come at the end"
    labels = analysis_figures._design_labels(plan)
    assert labels["f"] == "Smallest cost found, at the starting design (no time was left)"
    assert labels["g"] == "Load sum"
    best = Table(_cells(["code"] * 3))
    plan = analysis_figures._plan_for({"result_labels": {"f": "Smallest cost found"}}, None, best)
    assert analysis_figures._design_labels(plan)["f"] == "Smallest cost found"
    import inspect

    from core import frame_figure

    assert inspect.getsource(analysis_figures.design_says) == inspect.getsource(osearch.design_says), "the copy is equal"
    assert inspect.getsource(analysis_figures.reported_design) == inspect.getsource(osearch.reported_design), (
        "the copy is equal")
    for text in ("The cost of the design", "Cost; per run", "a" * 60, "word " * 15, "", None, "Rate (per s). More", "a\nb"):
        assert analysis_figures._short(text) == frame_figure._short(text), text


def test_a_free_figure_caption_says_nothing_of_the_rows_and_the_study_count_counts_settings(tmp_path: Path) -> None:
    """A figure the analysis drew has no record of which rows it drew: no line of FI's helper gives it words (the
    placement itself is tested in test_fi_places_a_free_figure_without_a_sentence_about_the_rows_...). The study's own
    count (kept for the replay of the other arm) counts the distinct settings stamped at the start."""

    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "best_design.json").write_text("{}", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": _cells(["start"] * 3)}), encoding="utf-8")
    (tmp_path / ".fi" / "optimisation").mkdir(parents=True)
    (tmp_path / osearch.AT_BEST_RECORD).write_text(json.dumps({"done": False, "why": "no time was left"}), encoding="utf-8")
    assert results_by_setting.extreme_line_design(tmp_path, "cost_vs_scale") == "", "no line of FI's helper"
    assert results_by_setting.study_start_count(tmp_path) == (
        "In this study, every setting's results are at the starting design (the baseline), as "
        f"{osearch.LIST_IN_FILE} says.")
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": _cells(["start", "best", "best"])}), encoding="utf-8")
    assert results_by_setting.study_start_count(tmp_path).startswith("In this study, 1 of the 3 settings' results are")
    # known negatives: every row at the best design, or code that read none of the design variables
    for at in ("best", "code"):
        (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": _cells([at] * 3)}), encoding="utf-8")
        assert results_by_setting.study_start_count(tmp_path) == ""


def test_the_coder_is_told_to_copy_the_record_words_and_to_read_the_ledger_level() -> None:
    from core.engine_base import _SEARCH_PROTOCOL

    assert "design_from" in _SEARCH_PROTOCOL and '"says"' in _SEARCH_PROTOCOL
    assert '`level`' in _SEARCH_PROTOCOL
    # A figure of many settings, each at its own best design, does not list a sentence for each below its axis (a
    # recorded figure had 14 of them under each panel, over each other): the caption says it.
    flat = " ".join(_SEARCH_PROTOCOL.split())
    assert "When they differ (each setting at its own best design), the figure carries none of them" in flat
    assert "carries their `design_from[\"says\"]` word for word" not in flat
    assert "where it could (FI's own tables say which" not in _SEARCH_PROTOCOL


def test_fi_places_a_free_figure_with_one_sentence_about_the_study_and_its_own_search_figure_without(
        tmp_path: Path) -> None:
    from core import figure_facts
    from core.engine_base import _place_figures

    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "best_design.json").write_text("{}", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": _cells(["start"] * 3)}), encoding="utf-8")
    (tmp_path / ".fi" / "optimisation").mkdir(parents=True)
    (tmp_path / osearch.AT_BEST_RECORD).write_text(json.dumps({"done": False, "why": "no time was left"}), encoding="utf-8")
    names = ("cost_vs_scale.png", "cost_by_part.png", "search_progress.png")
    records = {name: {"axes": [{"xlabel": "Scale", "ylabel": "Cost", "series": [{"label": "a", "shows": "yes"}]}]}
               for name in names}
    # cost_vs_scale has one line FI's helper drew of the declared extreme f, from settings at the starting design
    start = {"at": "start", "why": "no time was left", "results": ["f"]}
    folder = tmp_path / figure_facts.RECORDS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cost_vs_scale.seed0.json").write_text(json.dumps(
        {"axes": [{"lines": [{"label": "f (at least)", "kind": "data", "gid": "fi_extreme:f"}]}]}), encoding="utf-8")
    groups = {f"scale={n}": {"where": {"scale": n}, "how": "at_least", "value": 1.0,
                             "winner": {"value": 1.0, "design_from": start}} for n in (1, 2)}
    (tmp_path / "raw" / "extremes.json").write_text(json.dumps({"metrics": {"f": {"kind": "largest", "groups": groups}}}),
                                                    encoding="utf-8")
    state = {"design": {"figures_planned": list(records)}, "figures": list(records), "figure_records": records,
             "quest_root": str(tmp_path)}
    draft = "# T\n\n## Results\n\nFigure 1 shows the cost.\n\nFigure 2 shows the search.\n\nFigure 3 is a part.\n"
    out, _placed, _written = _place_figures(draft, state, root=tmp_path)  # type: ignore[arg-type]
    caption = {name: next(line for line in out.splitlines() if f"](figures/{name})" in line) for name in records}
    # The sentence about the study stands only beside the figure FI's record says draws a setting at the starting design.
    assert caption["cost_vs_scale.png"].count("In this study") == 1, caption["cost_vs_scale.png"]
    assert "In this study, every setting's results are at the starting design" in caption["cost_vs_scale.png"]
    assert "In this study" not in caption["cost_by_part.png"], "FI's record says nothing of the rows this figure draws"
    assert "starting design" not in caption["search_progress.png"], "FI's own search figure says what it draws"


def test_a_figure_drawn_by_fi_keeps_plain_labels_on_its_threshold_and_nominal_lines() -> None:
    from core import analysis_figures

    class Table:
        _thresholds = {"limit": 0.5}

        def __init__(self, cells):
            self._cells = cells
            self._references = {"f": {c["key"]: 1.0 for c in cells}}

        def keys(self):
            return [c["key"] for c in self._cells]

        def setting(self, key):
            return next(c["cell"] for c in self._cells if c["key"] == key)

    table = Table(_cells(["start"] * 3))
    plan = analysis_figures._plan_for({"result_labels": {"f": "Smallest cost found"}, "nominal": {"f": 0.9}}, None, table)
    assert analysis_figures._design_labels(plan)["f"] == "Smallest cost found, at the starting design (no time was left)"
    # the reference of the result keeps the result's label the calls draw under, so the frame names it the expected value
    assert plan["references"]["f"]["label"] == plan["labels"]["f"] == "Smallest cost found"
    assert plan["references"]["f_nominal"]["label"] == "Nominal level of Smallest cost found = 0.9"
    assert plan["references"]["limit"]["label"] == "limit = 0.5"


# --- review 1: the gaps ---------------------------------------------------------------------------------------------------


def test_a_value_that_ends_the_writers_sentence_gets_its_full_stop() -> None:
    """The writer's next sentence begins right after the mark and no full stop was typed: FI's words that end the value (the
    design the rows ran at, or a bracket) end the sentence with a full stop, inside the mark so a refill keeps it."""
    start = pv.Records(cells=_cells(["start"] * 3))
    text = "The mean over the settings is {{v:f:mean @ scale=all}} The next sentence follows."
    filled, _values = pv.fill_values(text, start)
    assert pv.without_marks(filled) == ("The mean over the settings is 1.000 (mean over 3 settings, one run each), at the "
                                        "starting design. The next sentence follows."), pv.without_marks(filled)
    best = pv.Records(cells=_cells(["best"] * 3))
    got = pv.without_marks(pv.fill_values(text, best)[0])
    assert got == "The mean over the settings is 1.000 (mean over 3 settings, one run each). The next sentence follows.", got
    # the filled paper is its own fixed point: put the keys back and fill again, or check the marks against the record
    assert pv.fill_values(pv.to_placeholders(filled), start)[0] == filled
    assert not pv.verify_marks(filled, start).repaired
    # a paragraph that ends in the mark too
    assert pv.without_marks(pv.fill_values("It is {{v:f:mean @ scale=all}}\n\nNext.", start)[0]).startswith(
        "It is 1.000 (mean over 3 settings, one run each), at the starting design.\n\n")


def test_a_value_followed_by_the_writers_own_words_gets_no_added_full_stop() -> None:
    """Known negatives: the writer typed the stop (one stop, not two), the sentence goes on (a comma, a word, a bracket), the
    mark is a number with no words of FI's after it, the writer's unit follows it, or it stands in a list."""
    start = pv.Records(cells=_cells(["start"] * 3))
    best = pv.Records(cells=_cells(["best"] * 3))
    key = "{{v:f:mean @ scale=all}}"
    for rest in (", and then", " and then", ")"):
        got = pv.without_marks(pv.fill_values(f"It is {key}{rest}", start)[0])
        assert got.endswith(f"at the starting design{rest}"), got
    typed = pv.without_marks(pv.fill_values(f"It is {key}. The next.", start)[0])
    assert typed.endswith("at the starting design. The next.") and ".." not in typed, typed
    one = pv.without_marks(pv.fill_values("It is {{v:g:mean @ scale=1}} The next", best)[0])  # a number alone: no words of FI's
    assert one == "It is 1 The next", one
    assert pv.without_marks(pv.fill_values(f"- {key} The next", start)[0]).endswith("starting design The next")
    cells = _cells(["start"] * 3)
    for c in cells:  # a result whose name ends in its unit: the writer's unit after the mark stays
        c["metrics"]["heat_k"] = c["metrics"].pop("f")
        c[osearch.DESIGN_FROM]["results"] = ["heat_k"]
    unit = pv.without_marks(pv.fill_values("It reached {{v:heat_k:mean @ scale=all}} K in the end.", pv.Records(cells=cells))[0])
    assert "starting design K in the end." in unit and "design. K" not in unit, unit
    # a unit the plan declares, which the result's name does not end with, is no new sentence either
    plan = {"metrics": [{"id": "f", "unit": "MPa"}]}
    text = f"It reached {key} MPa at the end. {key} The next one."
    declared = pv.without_marks(pv.fill_values(text, pv.Records(cells=_cells(["best"] * 3), protocol=plan))[0])
    assert "each) MPa at the end." in declared and "each). MPa" not in declared, declared


def test_a_range_written_inside_math_carries_no_design_words() -> None:
    """The bare form of a value (written where markup is not read: inside math) is the number alone, for a range too."""
    rec = pv.Records(cells=_cells(["start", "start", "start"]))
    got = pv.resolve("f:mean @ scale=each | range", rec)
    assert got.text.endswith(", at the starting design")
    assert "design" not in got.bare
    filled, _values = pv.fill_values("$x = {{v:f:mean @ scale=each | range}}$", rec, plain=lambda _at: True)
    assert "design" not in filled and filled.startswith("$x = ") and filled.endswith("$"), filled


def _repeated(at: list[str]) -> list[dict]:
    """``_cells`` with four runs each, so a value has an interval to judge by."""
    out = _cells(at)
    for n, c in enumerate(out, start=1):
        c.update(planned=4, ok=4, metrics={"f": {"values": [0.5 * n + d for d in (-0.01, 0.0, 0.01, 0.0)]},
                                           "g": {"values": [1.0 * n + d for d in (-0.01, 0.0, 0.01, 0.0)]}})
    return out


def test_a_comparison_a_trend_and_a_vs_key_say_the_design_of_their_rows() -> None:
    protocol = {"grid": {"scale": [1, 2, 3]}, "metrics": [{**METRICS[0], "reference": {"formula": "1.0", "kind": "value"}},
                                                          METRICS[1]]}
    start = pv.from_cells(_repeated(["start"] * 3), protocol)
    vs = pv.resolve("f:mean @ scale=each | vs ref", start)
    assert vs.filled and vs.text.endswith(", at the starting design"), vs.text
    trend = pv.resolve("trend:f over scale @ ", start)
    assert trend.filled and "at the starting design" in trend.text, trend.text
    comparison = pv.resolve("comparison:f mean vs g mean @ scale=each", start)
    assert comparison.filled and "at the starting design" in comparison.text, comparison.text
    # known negatives: rows at the best design, and a quantity the search does not watch
    best = pv.from_cells(_repeated(["best"] * 3), protocol)
    for key in ("f:mean @ scale=each | vs ref", "trend:f over scale @ ", "comparison:f mean vs g mean @ scale=each"):
        assert "design" not in pv.resolve(key, best).text, key
    assert "design" not in pv.resolve("trend:g over scale @ ", start).text


def _shape_cells(at: dict[str, str]) -> list[dict]:
    out = []
    for shape, where in at.items():
        entry = {"at": where, **({"why": "no time was left"} if where == "start" else {}),
                 **({"alternative": {"shape": shape}} if where == "best" else {}), "results": ["f"]}
        entry["says"] = osearch.design_says([entry])
        for s in (1.0, 2.0, 3.0):
            v = s * (1.0 if shape == "cup" else 3.0)
            out.append({"key": f"scale={s},shape={shape}", "cell": {"scale": s, "shape": shape},
                        "metrics": {"f": [v - 0.1, v + 0.1]}, osearch.DESIGN_FROM: entry})
    return out


def _draw(tmp_path: Path, frame5: Path, cells: list[dict], shapes=("cup",), result_labels=None) -> dict:
    import types

    from core import analysis_figures as af

    from fi_frame import Table

    table = Table(cells, ["f"])

    def body(fig, t):
        for shape in shapes:
            fig.line(0, shape, [1.0, 2.0, 3.0], [t.mean("f", f"scale={s},shape={shape}") for s in (1.0, 2.0, 3.0)], "f")

    spec = {"id": "g", "file": "g.png", "panels": 1, "x": "scale", "series": "shape", "shows": ["f"],
            "settings": {"scale": [1.0, 2.0, 3.0], "shape": ["cup", "mug"]},
            "result_info": {"f": {"description": "The cost of the design", "unit": "run"}},
            **({"result_labels": result_labels} if result_labels else {})}
    out = af.run_figures([spec], types.SimpleNamespace(figure_g=body), table, str(tmp_path / "figures"))[0]
    assert out["status"] == "ok", out
    return json.loads((frame5 / "g.calls.json").read_text(encoding="utf-8"))["panels"][0]


@pytest.fixture
def frame_table(tmp_path, monkeypatch, frame5):
    """The frame's table code beside the frame (``frame5`` writes the frame and the drawing calls)."""
    from core import skeleton

    (tmp_path / "code" / skeleton.TABLE_FILE).write_text(skeleton.TABLE_SOURCE, encoding="utf-8")
    monkeypatch.delitem(sys.modules, "fi_table", raising=False)
    yield frame5
    sys.modules.pop("fi_table", None)


def test_a_drawn_axis_with_no_plan_label_is_named_by_the_description_never_the_id(tmp_path: Path, frame_table: Path) -> None:
    panel = _draw(tmp_path, frame_table, _shape_cells({"cup": "start", "mug": "start"}))
    label = panel["y"]["label"]
    assert label == "The cost of the design (run), at the starting design (no time was left)", label
    named = _draw(tmp_path, frame_table, _shape_cells({"cup": "start", "mug": "start"}), result_labels={"f": "Smallest cost"})
    assert named["y"]["label"] == "Smallest cost (run), at the starting design (no time was left)", named["y"]["label"]


def test_a_drawn_axis_is_worded_from_the_rows_the_figure_read(tmp_path: Path, frame_table: Path) -> None:
    """Every row of the study is not every row of the figure: one that draws only the rows at the best design says so."""
    cells = _shape_cells({"cup": "best", "mug": "start"})
    only_best = _draw(tmp_path, frame_table, cells, shapes=("cup",))
    assert only_best["y"]["label"] == "The cost of the design (run), at the best design found for shape = cup", only_best
    both = _draw(tmp_path, frame_table, cells, shapes=("cup", "mug"))
    assert both["y"]["label"].endswith("best design found at 3 settings, starting design at 3"), both["y"]["label"]
    every_best = _draw(tmp_path, frame_table, _shape_cells({"cup": "best", "mug": "best"}), shapes=("cup", "mug"))
    assert every_best["y"]["label"] == "The cost of the design (run), at the best design found for each setting's alternative"


def test_a_series_drawn_under_the_result_id_is_worded_from_the_rows_its_body_read(tmp_path: Path, frame_table: Path) -> None:
    """Not a curve of a setting and no panel held: FI's check of the drawn values looks at every setting of each x (both
    shapes), but the body read only the rows at the best design, and the axis and the legend say so."""
    import types

    from core import analysis_figures as af
    from fi_frame import Table

    table = Table(_shape_cells({"cup": "best", "mug": "start"}), ["f"])

    def body(fig, t):
        fig.line(0, "f", [1.0, 2.0, 3.0], [t.mean("f", f"scale={s},shape=cup") for s in (1.0, 2.0, 3.0)], "f")

    spec = {"id": "g", "file": "g.png", "panels": 1, "x": "scale", "series": ["f"], "shows": ["f"],
            "settings": {"scale": [1.0, 2.0, 3.0], "shape": ["cup", "mug"]},
            "result_info": {"f": {"description": "The cost of the design", "unit": "run"}}}
    out = af.run_figures([spec], types.SimpleNamespace(figure_g=body), table, str(tmp_path / "figures"))[0]
    assert out["status"] == "ok", out
    words = "The cost of the design (run), at the best design found for shape = cup"
    record = json.loads((frame_table / "g.calls.json").read_text(encoding="utf-8"))
    assert record["panels"][0]["y"]["label"] == words, record["panels"][0]["y"]
    assert record["legend"]["entries"] == [words], record["legend"]


def _stored_quest(tmp_path: Path, at_best: dict | None) -> tuple[Path, dict]:
    """A search study's quest as an FI before ``design_from`` left it: the trial record unstamped."""
    root = tmp_path / "stored"
    (root / "raw").mkdir(parents=True)
    (root / "results").mkdir()
    (root / "results" / "best_design.json").write_text("{}", encoding="utf-8")
    summary = _summary(START)
    for n, c in enumerate(summary["cells"]):
        if c.get("level") is None:
            c.update(planned=2, ok=2, failed=0, metrics={"f": {"values": [1.0 + n, 1.5 + n]}, "g": {"values": [2.0 + n, 2.5 + n]}})
    (root / "raw" / "trials.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (root / "raw" / "ledger.jsonl").write_text(
        "\n".join(json.dumps({"cell": c["key"], "trial": 0}) for c in _summary(START)["cells"] if c.get("level") is None)
        + "\n", encoding="utf-8")
    if at_best is not None:
        (root / ".fi" / "optimisation").mkdir(parents=True)
        (root / osearch.AT_BEST_RECORD).write_text(json.dumps(at_best), encoding="utf-8")
    return root, {"optimisation": BLOCK, "metrics": METRICS}


def test_a_stored_search_study_gets_the_record_words_when_its_paper_is_written(tmp_path: Path) -> None:
    from core import asked_results

    why = "no time was left after the search and its check"
    root, protocol = _stored_quest(tmp_path, {"done": False, "why": why})
    assert optimise.stamp_stored(root, protocol) is True
    top = _top(root / "raw" / "trials.json")
    assert {c[osearch.DESIGN_FROM]["at"] for c in top} == {"start"} and {c[osearch.DESIGN_FROM]["why"] for c in top} == {why}
    lines = [json.loads(x) for x in (root / "raw" / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert all(line[osearch.DESIGN_FROM]["at"] == "start" for line in lines)
    rec = pv.records_of(root, protocol)
    assert f"| Smallest cost found, at the starting design ({why}) |" in asked_results.table(
        rec, [{"metric": "f", "name": "the cost"}], protocol)
    built = results_by_setting.write(root, protocol)
    assert any(f"at the starting design ({why})" in t.paper_caption for t in built.tables if t.value == "f")
    assert results_by_setting.design_note(root).startswith("Each setting is at the starting design")
    before = (root / "raw" / "trials.json").read_bytes()
    assert optimise.stamp_stored(root, protocol) is False and (root / "raw" / "trials.json").read_bytes() == before


def test_a_stored_pass_at_the_best_design_is_stamped_and_stays_kept(tmp_path: Path) -> None:
    rows = [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **START}, "alternative": {"shape": s}, "at": "best"}
            for s in ("cup", "mug")]
    root, protocol = _stored_quest(tmp_path, None)
    rec = {"done": True, "rows": rows, "trials_sha256": _sha(root / "raw" / "trials.json")}
    (root / ".fi" / "optimisation").mkdir(parents=True)
    (root / osearch.AT_BEST_RECORD).write_text(json.dumps(rec), encoding="utf-8")
    assert optimise.stamp_stored(root, protocol) is True
    assert {c[osearch.DESIGN_FROM]["at"] for c in _top(root / "raw" / "trials.json")} == {"best"}
    kept = json.loads((root / osearch.AT_BEST_RECORD).read_text(encoding="utf-8"))
    assert kept["trials_sha256"] == _sha(root / "raw" / "trials.json"), "the record's hash follows the stamp"


def test_no_stamp_for_a_measurement_or_a_search_with_no_scan(tmp_path: Path) -> None:
    root, protocol = _stored_quest(tmp_path, {"done": False, "why": "x"})
    before = (root / "raw" / "trials.json").read_bytes()
    assert optimise.stamp_stored(root, {"metrics": METRICS}) is False
    no_scan = {**BLOCK}
    no_scan.pop("grid", None)
    assert optimise.stamp_stored(root, {"optimisation": no_scan, "metrics": METRICS}) is False
    assert (root / "raw" / "trials.json").read_bytes() == before


def test_the_write_step_stamps_a_stored_study_before_it_reads_the_record() -> None:
    import inspect

    from core.engine_write import WriteStageMixin

    source = inspect.getsource(WriteStageMixin._node_write)
    assert "stamp_stored(" in source
    assert source.index("stamp_stored(") < source.index("_write_whole_paper(")


@pytest.mark.asyncio
async def test_a_pass_cut_by_the_clock_or_stopped_by_an_error_puts_the_scan_back_stamped(tmp_path: Path, monkeypatch) -> None:
    import types

    root, _rec = await _execute(tmp_path, grid={"scale": [1.0, 2.0]})
    protocol = _protocol(grid={"scale": [1.0, 2.0]})

    async def cut(*_a, **_k):
        return types.SimpleNamespace(cells=[types.SimpleNamespace(rows=[{}], timed_out=True)])

    async def stopped(*_a, **_k):
        raise RuntimeError("the machine went away")

    for fake, why in ((cut, "the time left ran out after 1 of the 2 settings ran again"),
                      (stopped, "the run of the settings at the best design stopped on an error")):
        (root / osearch.AT_BEST_RECORD).unlink(missing_ok=True)
        monkeypatch.setattr(optimise._trials, "run_trials", fake)
        out = await optimise.run_at_best(LocalExecutor(), sys.executable, root, "code/simulate.py", protocol, base_seed=0,
                                         timeout_s=300)
        assert out["done"] is False and out["why"] == why
        top = _top(root / "raw" / "trials.json")
        assert {c[osearch.DESIGN_FROM]["at"] for c in top} == {"start"} and {c[osearch.DESIGN_FROM]["why"] for c in top} == {why}
        assert all(c["cell"]["x"] == 0.0 for c in top), "the scan's rows were put back"


def test_a_keyword_read_and_a_levels_read_are_kept_like_a_positional_one() -> None:
    from core.analysis_figures import _BodyReads

    class Table:
        def mean(self, name, key):
            return 1.0

        def paired(self, name_a, name_b, key):
            return []

        def levels(self, name, factor, key, **fixed):
            return {}

    reads = _BodyReads(Table())
    reads.mean(name="f", key="k=1")
    reads.mean("g", key="k=2")
    reads.paired(name_a="f", name_b="g", key="k=3")
    reads.levels("h", "k", "k=4")
    reads.levels(name="i", factor="k", key="k=5")
    assert reads._fi_read_at == {"f": {"k=1", "k=3"}, "g": {"k=2", "k=3"}, "h": {"k=4"}, "i": {"k=5"}}


def test_a_figure_that_reads_by_keyword_only_the_rows_at_the_best_design_says_so(tmp_path: Path, frame_table: Path) -> None:
    import types

    from core import analysis_figures as af
    from fi_frame import Table

    table = Table(_shape_cells({"cup": "best", "mug": "start"}), ["f"])

    def body(fig, t):
        fig.line(0, "cup", [1.0, 2.0, 3.0], [t.mean(name="f", key=f"scale={s},shape=cup") for s in (1.0, 2.0, 3.0)], "f")

    spec = {"id": "g", "file": "g.png", "panels": 1, "x": "scale", "series": "shape", "shows": ["f"],
            "settings": {"scale": [1.0, 2.0, 3.0], "shape": ["cup", "mug"]},
            "result_info": {"f": {"description": "The cost of the design", "unit": "run"}}}
    out = af.run_figures([spec], types.SimpleNamespace(figure_g=body), table, str(tmp_path / "figures"))[0]
    assert out["status"] == "ok", out
    label = json.loads((frame_table / "g.calls.json").read_text(encoding="utf-8"))["panels"][0]["y"]["label"]
    assert label == "The cost of the design (run), at the best design found for shape = cup", label


def test_a_finished_record_of_another_trial_record_stamps_nothing(tmp_path: Path, caplog) -> None:
    import logging

    rows = [{"cell": {"scale": 1.0, "mesh": 0.5, "shape": s, **START}, "alternative": {"shape": s}, "at": "best"}
            for s in ("cup", "mug")]
    root, protocol = _stored_quest(tmp_path, None)
    (root / ".fi" / "optimisation").mkdir(parents=True)
    (root / osearch.AT_BEST_RECORD).write_text(json.dumps({"done": True, "rows": rows, "trials_sha256": "0" * 64}),
                                               encoding="utf-8")
    before = (root / "raw" / "trials.json").read_bytes()
    with caplog.at_level(logging.INFO):
        assert optimise.stamp_stored(root, protocol, None, logging.getLogger("stale")) is False
    assert (root / "raw" / "trials.json").read_bytes() == before
    assert not any(isinstance(c.get(osearch.DESIGN_FROM), dict) for c in _top(root / "raw" / "trials.json"))
    assert sum(1 for r in caplog.records if r.name == "stale") == 1


def test_a_missing_trial_record_is_no_warning(tmp_path: Path, caplog) -> None:
    import logging

    root, protocol = _stored_quest(tmp_path, None)
    (root / "raw" / "trials.json").unlink()
    with caplog.at_level(logging.WARNING):
        assert optimise.stamp_stored(root, protocol, None, logging.getLogger("missing")) is False
    assert not caplog.records


@pytest.mark.parametrize("key", ["f:mean @ scale=each | max", "f:mean @ scale=each | range",
                                 "f:mean @ scale=each | vs ref", "trend:f over scale @ ", "comparison:f mean vs g mean @ scale=each"])
def test_that_some_settings_ran_at_the_starting_design_is_not_said_beside_each_number_of_the_text(key: str) -> None:
    """Printed after every value of a paragraph it hid the results; the Run paragraph counts those settings once, and FI's
    tables still say it. Values all at the starting design keep the words beside them."""
    protocol = {"grid": {"scale": [1, 2, 3]}, "metrics": [{**METRICS[0], "reference": {"formula": "1.0", "kind": "value"}},
                                                          METRICS[1]]}
    mixed, start = (pv.resolve(key, pv.from_cells(_repeated(at), protocol)) for at in (["start", "best", "best"], ["start"] * 3))
    assert "at the starting design at some settings" in mixed.text, mixed.text
    alone = mixed.in_text()
    assert alone.filled and "design" not in alone.text and alone.numbers == mixed.numbers, alone.text
    assert alone.text == mixed.text.replace(", at the starting design at some settings", ""), alone.text
    assert "at the starting design" in start.in_text().text, start.in_text().text
