"""Each row of a search study's trial record says which design it ran at, and FI words its labels from that record.

core/optimise_search.py ``design_from`` stamps every entry of ``raw/trials.json`` (and every line of ``raw/ledger.jsonl``)
with ``design_from``: ``start`` (the starting design, and why), ``best`` (the best design found for its alternative),
``scanned`` (the coarse scan maps the design itself) or ``code`` (the code read none of the design variables FI passed in).
The labels FI composes (the asked-results table, the per-setting tables, a value's tail, an FI-drawn figure's labels and a
free figure's caption) take their words from it, never from the plan's text. Neutral toy simulations."""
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
    assert osearch.design_says([{"at": "start"}]) == "at the starting design (not searched)"
    assert osearch.design_tail([start, start]) == ", at the starting design"
    assert osearch.design_tail([best, start]) == ", at the starting design at some settings"
    assert osearch.design_tail([best]) == "" and osearch.design_tail([]) == ""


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
    assert plan["labels"]["f"] == "Smallest cost found, at the starting design (no time was left)"
    assert plan["labels"]["g"] == "Load sum"
    best = Table(_cells(["code"] * 3))
    assert analysis_figures._plan_for({"result_labels": {"f": "Smallest cost found"}}, None, best)["labels"]["f"] == \
        "Smallest cost found"
    import inspect

    assert inspect.getsource(analysis_figures.design_says) == inspect.getsource(osearch.design_says), "the copy is equal"


def test_a_free_figure_caption_ends_with_which_design_the_rows_are_at(tmp_path: Path) -> None:
    from core.engine_base import _figure_caption_text

    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "best_design.json").write_text("{}", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": _cells(["start"] * 3)}), encoding="utf-8")
    (tmp_path / ".fi" / "optimisation").mkdir(parents=True)
    (tmp_path / osearch.AT_BEST_RECORD).write_text(json.dumps({"done": False, "why": "no time was left"}), encoding="utf-8")
    note = results_by_setting.figure_design_note(tmp_path)
    assert note.startswith("Each setting is at the starting design (the baseline)") and "no time was left" in note
    record = {"axes": [{"xlabel": "Scale", "ylabel": "Cost", "series": [{"label": "search", "shows": "yes"}]}]}
    caption = _figure_caption_text("cost_vs_scale.png", record, n_seeds=None, design=note)
    assert caption.endswith(note)
    # known negatives: every row at the best design, or code that read none of the design variables
    for at in ("best", "code"):
        (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": _cells([at] * 3)}), encoding="utf-8")
        assert results_by_setting.figure_design_note(tmp_path) == ""


def test_the_coder_is_told_to_copy_the_record_words_and_to_read_the_ledger_level() -> None:
    from core.engine_base import _SEARCH_PROTOCOL

    assert "design_from" in _SEARCH_PROTOCOL and '"says"' in _SEARCH_PROTOCOL
    assert '`level`' in _SEARCH_PROTOCOL
    assert "where it could (FI's own tables say which" not in _SEARCH_PROTOCOL


def test_fi_places_a_free_figure_with_the_sentence_and_its_own_search_figure_without(tmp_path: Path) -> None:
    from core.engine_base import _place_figures

    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "best_design.json").write_text("{}", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": _cells(["start"] * 3)}), encoding="utf-8")
    (tmp_path / ".fi" / "optimisation").mkdir(parents=True)
    (tmp_path / osearch.AT_BEST_RECORD).write_text(json.dumps({"done": False, "why": "no time was left"}), encoding="utf-8")
    records = {name: {"axes": [{"xlabel": "Scale", "ylabel": "Cost", "series": [{"label": "a", "shows": "yes"}]}]}
               for name in ("cost_vs_scale.png", "search_progress.png")}
    state = {"design": {"figures_planned": list(records)}, "figures": list(records), "figure_records": records,
             "quest_root": str(tmp_path)}
    draft = "# T\n\n## Results\n\nFigure 1 shows the cost.\n\nFigure 2 shows the search.\n"
    out, _placed, _written = _place_figures(draft, state, root=tmp_path)  # type: ignore[arg-type]
    caption = {name: next(line for line in out.splitlines() if f"](figures/{name})" in line) for name in records}
    assert "Each setting is at the starting design (the baseline)" in caption["cost_vs_scale.png"]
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

    plan = analysis_figures._plan_for({"result_labels": {"f": "Smallest cost found"}, "nominal": {"f": 0.9}}, None,
                                      Table(_cells(["start"] * 3)))
    words = "Smallest cost found, at the starting design (no time was left)"
    assert plan["labels"]["f"] == words
    assert plan["references"]["f"]["label"] == words, "the reference of the result keeps the result's label"
    assert plan["references"]["f_nominal"]["label"] == "Nominal level of Smallest cost found = 0.9"
    assert plan["references"]["limit"]["label"] == "limit = 0.5"
