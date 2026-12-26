"""A setting the code reads must be a setting the study has (core/grid_keys.py, read before the run through
core/static_checks.py). Neutral toy code; the fake model returns the code it is told to."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import grid_keys as gk
from core.config import Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig
from core.engine import Engine

PROTOCOL = {
    "grid": {"rate": [1, 2, 4], "size": [10, 20]},
    "oracles": [{"name": "c", "kind": "special_case", "case": {"rate": 1, "offset": 0.5}}],
    "fixed": {"gain": 3.0},
}

SIM_BAD = '''\
def run_cell(cell):
    rate = float(cell.get("rate_hz", cell.get("freq", 1.0)))
    size = cell["size"]
    return {"y": rate * size}
'''
SIM_OK = '''\
def run_cell(cell):
    rate = float(cell["rate"])
    size = cell["size"]
    offset = cell.get("offset", 0.0)
    gain = cell.get("gain", 3.0)
    return {"y": rate * size + offset * gain}
'''
ANALYSIS_BAD = '''\
import json, os
record = json.load(open(os.environ["FI_TRIALS"]))
for entry in record["cells"]:
    rate = entry["cell"].get("rate_hz", 1.0)
    n = entry["cell"]["count"]
'''
ANALYSIS_OK = '''\
import json, os
record = json.load(open(os.environ["FI_TRIALS"]))
for entry in record["cells"]:
    c = entry["cell"]
    rate = c["rate"]
    size = c.get("size")
    ok = entry["ok"]
    m = entry["metrics"]["y"]
'''


def _names(files: dict[str, str], protocol: dict[str, Any] | None = PROTOCOL) -> list[tuple[str, tuple[str, ...]]]:
    return [(r.script, r.keys) for r in gk.problems(files, protocol)]


def test_a_read_of_a_name_the_grid_does_not_have_is_caught_with_its_line_and_the_real_names() -> None:
    found = gk.problems({"simulate.py": SIM_BAD}, PROTOCOL)
    assert [(r.script, r.line, r.keys) for r in found] == [("simulate.py", 2, ("rate_hz", "freq"))]
    said = found[0].says(["rate", "size"])
    assert "simulate.py line 2" in said and "`rate_hz` or `freq`" in said and "`rate`, `size`" in said
    text = gk.directive(found, PROTOCOL)
    assert "did you mean `rate`?" in text and "`rate`, `size`" in text and text.rstrip().endswith("change nothing else.")
    assert "default" in text


def test_the_analysis_reads_a_cell_out_of_the_record_and_is_checked_the_same_way() -> None:
    got = _names({"experiment.py": ANALYSIS_BAD})
    assert ("experiment.py", ("rate_hz",)) in got and ("experiment.py", ("count",)) in got


def test_names_the_study_has_pass_in_every_form_it_gives_them() -> None:
    # the grid's axes, a check's case, a fixed setting, FI's own record fields, and a chain of spellings with one right
    assert _names({"simulate.py": SIM_OK, "experiment.py": ANALYSIS_OK}) == []
    chain = 'def run_cell(cell):\n    return {"y": cell.get("rate_hz", cell.get("rate", 1.0))}\n'
    assert _names({"simulate.py": chain}) == []
    either = 'def run_cell(cell):\n    return {"y": cell.get("rate_hz") or cell.get("size")}\n'
    assert _names({"simulate.py": either}) == []


def test_an_optional_setting_with_a_fallback_that_is_like_none_of_the_studys_passes() -> None:
    src = 'def run_cell(cell):\n    return {"y": cell["rate"] * cell.get("tolerance", 0.5)}\n'
    assert _names({"simulate.py": src}) == []
    # ... but without a fallback it can only fail, and a name spelt like a study setting is a fault either way
    assert _names({"simulate.py": 'def run_cell(cell):\n    return {"y": cell["tolerance"]}\n'}) == [
        ("simulate.py", ("tolerance",))]
    assert _names({"simulate.py": 'def run_cell(cell):\n    return {"y": cell.get("size_px", 5)}\n'}) == [
        ("simulate.py", ("size_px",))]


@pytest.mark.parametrize("src", [
    "def run_trial(cell, i, seed):\n    noise = lambda: cell['rate_hz']\n    return {'y': noise()}\n",
    "def run_trial(cell, i, seed):\n    def model(x):\n        return x * cell['rate_hz']\n    return {'y': model(1)}\n",
    "def run_trial(cell, i, seed):\n    sol = solve_ivp(lambda t, y: -cell['rate_hz'] * y, (0, 1), [1.0])\n"
    "    return {'y': sol}\n",
    "def run_trial(cell, i, seed):\n    c = cell\n    def model(x):\n        def inner():\n"
    "            return c.get('rate_hz')\n        return inner()\n    return {'y': model(1)}\n",
])
def test_a_setting_read_inside_a_lambda_or_a_closure_is_a_read(src: str) -> None:
    assert [r.keys for r in gk.reads(src, "simulate.py")] == [("rate_hz",)]
    assert _names({"simulate.py": src}) == [("simulate.py", ("rate_hz",))]


def test_a_nested_function_that_rebinds_the_name_does_not_read_a_setting() -> None:
    src = ("def run_trial(cell, i, seed):\n    c = cell\n    def model(c):\n        return c['rate_hz']\n"
           "    def other():\n        c = {'rate_hz': 1}\n        return c['rate_hz']\n"
           "    f = lambda c: c['rate_hz']\n    return {'y': model({}) + other() + f({}) + c['rate']}\n")
    assert [r.keys for r in gk.reads(src, "simulate.py")] == [("rate",)]


@pytest.mark.parametrize("src", [
    "def summarise(rows):\n    best = max(rows, key=lambda cell: cell['score'])\n    return best\n",
    "def rank(cells):\n    return sorted(cells, key=lambda setting: setting['mse'])\n",
    "best = min(results, key=lambda cell: cell['loss'])\n",
])
def test_a_lambda_parameter_named_like_a_setting_is_not_one_by_its_name(src: str) -> None:
    """A ``key=lambda cell: ...`` over other rows reads those rows, not the run's settings: no read, and no stop."""
    assert gk.reads(src, "simulate.py") == []
    assert _names({"simulate.py": src}) == []


@pytest.mark.parametrize("src", [
    "def run_trial(cell, i, seed):\n    f = lambda c: c['rate_hz']\n    return {'y': f(cell)}\n",
    "def run_trial(cell, i, seed):\n    f = lambda t, cell: cell['rate_hz'] * t\n    return {'y': f(1.0, cell)}\n",
    "def run_trial(cell, i, seed):\n    return {'y': (lambda c: c['rate_hz'])(cell)}\n",
    "def run_trial(cell, i, seed):\n    f = lambda t, c=cell: c['rate_hz'] * t\n    return {'y': f(1.0)}\n",
])
def test_a_lambda_called_with_the_run_s_settings_reads_them(src: str) -> None:
    assert [r.keys for r in gk.reads(src, "simulate.py")] == [("rate_hz",)]
    assert _names({"simulate.py": src}) == [("simulate.py", ("rate_hz",))]


def test_a_dict_that_is_not_a_setting_is_not_read_as_one() -> None:
    src = ('def run_cell(cell):\n    table = {"a": 1}\n    other = dict(table)\n'
           '    return {"y": table["a"] + other.get("b", 0) + cell["rate"]}\n')
    assert _names({"simulate.py": src}) == []


KINETICS = '''\
def main():
    record = load()
    cells = []
    for entry in record["cells"]:
        setting = entry["cell"]
        result = {"rate": float(setting["rate"]), "fit_failure_fraction": 0.0, "by_method": {"weighted": {}}}
        cells.append(result)
    supported = [
        cell for cell in cells
        if cell["fit_failure_fraction"] <= 0.01
        and abs(cell["by_method"]["weighted"]["ea_bias_j_mol"]) <= 0.05
    ]
    largest = max(cell["fit_failure_fraction"] for cell in supported)
    return supported, largest
'''
def test_a_loop_variable_over_the_scripts_own_summaries_is_not_a_setting() -> None:
    assert _names({"experiment.py": KINETICS}) == []


def test_no_grid_means_nothing_to_compare_with() -> None:
    assert _names({"simulate.py": SIM_BAD}, {}) == [] and _names({"simulate.py": SIM_BAD}, None) == []
    assert gk.reads("def broken(:\n", "x.py") == []


def test_tests_and_caches_of_the_code_folder_are_not_read(tmp_path: Path) -> None:
    code = tmp_path / "code"
    (code / "tests").mkdir(parents=True)
    (code / "simulate.py").write_text(SIM_OK, encoding="utf-8")
    (code / "tests" / "test_x.py").write_text(SIM_BAD, encoding="utf-8")
    (code / "test_y.py").write_text(SIM_BAD, encoding="utf-8")
    assert list(gk.code_files(code)) == ["simulate.py"]


# ---- through the engine: sent back, repaired, and an honest stop when it stays -------------------------------------------


class _Client:
    def __init__(self, replies: list[str], asked: list[str]) -> None:
        self.replies, self.asked = replies, asked
        self.last_usage = None
        self.last_model = "test-model"

    async def chat(self, messages: list[dict[str, str]], **kw: Any) -> str:
        self.asked.append(messages[-1]["content"])
        return self.replies[min(len(self.asked), len(self.replies)) - 1]


def _engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replies: list[str]) -> tuple[Engine, list[str]]:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    asked: list[str] = []
    eng = Engine(Config(
        topic="a neutral topic", title="keys", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False, oracle_check="off"),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60, split_analysis=True),
        knowledge=KnowledgeConfig(enabled=False), output=OutputConfig(output_dir=tmp_path / "outputs"),
    ))
    eng._client = _Client(replies, asked)  # type: ignore[assignment]
    eng._protocol_block = lambda state: PROTOCOL  # type: ignore[method-assign]
    (eng.quest_root / "code").mkdir(parents=True, exist_ok=True)
    (eng.quest_root / "code" / "simulate.py").write_text(SIM_BAD, encoding="utf-8")
    return eng, asked


@pytest.mark.asyncio
async def test_a_misread_name_is_sent_back_and_a_repair_that_reads_the_right_one_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng, asked = _engine(tmp_path, monkeypatch, [json.dumps({"code": SIM_OK, "patch_summary": "renamed"})])
    assert await eng._static_gate({}) is None
    assert len(asked) == 1 and "reads a setting the study does not have" in asked[0] and "`rate_hz` or `freq`" in asked[0]
    assert (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == SIM_OK
    assert not (eng.quest_root / "needs" / "grid_keys_check.json").exists()
    # The same text is not read twice.
    assert await eng._static_gate({}) is None and len(asked) == 1


@pytest.mark.asyncio
async def test_a_misread_name_that_stays_is_recorded_and_the_quest_goes_on_without_asking_a_person(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng, asked = _engine(tmp_path, monkeypatch, [json.dumps({"code": SIM_BAD, "patch_summary": "no change"})])
    stop = await eng._static_gate({})
    assert len(asked) == 2, "asked twice, the code kept as written"
    # A name read from the code is a reading (core/stop_power.py): recorded and said in the paper, never a stop.
    assert stop is None
    note = eng._run_checks_note()
    assert "the study does not have" in note and "`rate_hz`" in note
    record = json.loads((eng.quest_root / "needs" / "grid_keys_check.json").read_text(encoding="utf-8"))
    assert record["reads"][0]["names"] == ["rate_hz", "freq"] and record["settings_of_the_study"] == ["rate", "size"]
    # A resume of the same text asks nothing more and goes on the same way.
    again = await eng._static_gate({})
    assert again is None and len(asked) == 2


@pytest.mark.asyncio
async def test_a_repair_that_is_not_the_same_code_is_not_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for i, reply in enumerate(("{}", json.dumps({"code": "def broken(:\n"}), json.dumps({"code": SIM_BAD}))):
        eng, asked = _engine(tmp_path / str(i), monkeypatch, [reply])
        assert await eng._static_gate({}) is None
        assert (eng.quest_root / "code" / "simulate.py").read_text(encoding="utf-8") == SIM_BAD, reply


@pytest.mark.asyncio
async def test_code_that_reads_only_the_studys_names_is_not_asked_about(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, asked = _engine(tmp_path, monkeypatch, ["{}"])
    (eng.quest_root / "code" / "simulate.py").write_text(SIM_OK, encoding="utf-8")
    assert await eng._static_gate({}) is None and asked == []


# A search for the best design keeps its fixed conditions, grid, search settings, sub-studies and design variables in
# protocol.optimisation; the names the code may read are the ones its cells are built from.
SEARCH_PROTOCOL = {"optimisation": {
    "fixed": {"gain": 3.0, "mode": "a", "width": 1, "tilt": 1},
    "grid": {"mode": ["a", "b"], "width": [1, 2]},
    "sub_studies": [{"name": "s", "vary": ["width"], "hold": {"mode": "a", "tilt": 1}}],
    "design_variables": [{"name": "layout", "shape": [2, 2], "kind": "continuous", "low": 0, "high": 1}],
    "baseline": {"values": {"layout": [[0, 1], [1, 0]]}},
    "numerical_settings": {"steps": {"search": 4, "check": [8, 16], "finer": "larger"}},
    "in_each_run": {"levels": [1, 2]},
}}
SEARCH_SIM = '''\
def run_cell(cell):
    return {"y": cell["gain"] * cell["width"] + cell["steps"] + sum(map(sum, cell["layout"])) + len(cell["levels"])
            + cell["tilt"] + (1 if cell["mode"] == "a" else 0)}
'''


def test_names_a_search_for_the_best_design_supplies_are_not_faults() -> None:
    assert gk.problems({"simulate.py": SEARCH_SIM}, SEARCH_PROTOCOL) == []


def test_a_name_a_search_never_supplies_is_still_a_fault() -> None:
    sim = SEARCH_SIM.replace('return {"y": ', 'return {"z": other(cell), "y": ', 1)
    assert sim != SEARCH_SIM  # the entry point hands its cell to the helper
    found = gk.problems({"simulate.py": sim + "\ndef other(cell):\n    return cell['nothing_gives_this']\n"}, SEARCH_PROTOCOL)
    assert [r.keys for r in found] == [("nothing_gives_this",)]


def test_a_name_only_the_top_level_of_the_plan_gives_is_not_supplied_to_a_search() -> None:
    plan = {"constants": {"ghost": 1}, "optimisation": {"design_variables": [{"name": "x", "kind": "continuous", "low": 0, "high": 1}],
                                                        "baseline": {"values": {"x": 0.5}}}}
    sim = "def run_cell(cell):\n    return {'y': cell['x'] + cell['ghost']}\n"
    assert [r.keys for r in gk.problems({"simulate.py": sim}, plan)] == [("ghost",)]


def test_every_key_the_cell_builders_emit_is_supplied_and_nothing_else_is() -> None:
    from core import optimise_search as search

    block = SEARCH_PROTOCOL["optimisation"]
    emitted: set[str] = set()
    emitted.update(search.cell_of(block, {"layout": [[0, 1], [1, 0]]}))
    for cell in search.iter_grid_cells(search.scan_grid(block)):
        emitted.update(cell)
    for level in range(2):
        emitted.update({n: v[level] for n, v in search.check_settings(block).items()})
    axes, names = gk.supplied_names(SEARCH_PROTOCOL)
    assert emitted <= names
    assert names - emitted <= {"level", "compared_in_each_run"}


def _project_with(tmp_path: Path, name: str, text: str, recorded: str | None) -> Path:
    from core import code_project

    code = tmp_path / "code"
    code.mkdir(parents=True)
    (code / name).write_text(text, encoding="utf-8")
    if recorded is not None:
        (tmp_path / ".fi").mkdir()
        (tmp_path / code_project.RECORD).write_text(json.dumps({name: code_project._sha(recorded)}), encoding="utf-8")
    return code


def test_a_script_is_skipped_only_when_fi_recorded_writing_it_unchanged(tmp_path: Path) -> None:
    own = "def rows(cell):\n    return cell['missing']\n"
    # FI's own copy, unchanged: its reads are FI's record, not settings.
    assert gk.code_files(_project_with(tmp_path / "a", "fi_search.py", own, own)) == {}
    # The same name in a study that FI did not write, or that was changed after FI wrote it: the study's code.
    assert list(gk.code_files(_project_with(tmp_path / "b", "fi_search.py", own, None))) == ["fi_search.py"]
    assert list(gk.code_files(_project_with(tmp_path / "c", "fi_search.py", own + "# edited\n", own))) == ["fi_search.py"]


# ---- a dict the code builds itself is not FI's cell, whatever it is called ------------------------------------------------
# FI hands the code its cell through the entry point's first parameter (run_cell / run_trial) and through its record
# (``entry["cell"]``). The check follows that cell through assignments, copies and calls; a dict the code fills itself is
# not the cell, even when a parameter that receives it is called ``settings``.

OWN_SETTINGS = '''\
BASE = {"ref_level": 2.0, "steps": 10}


def evaluate(x, settings):
    return x * settings["ref_level"] + settings["steps"]


def run_trial(cell, trial_id=0):
    st = dict(BASE)
    st["rate"] = cell["rate"]
    return {"y": CALL}
'''


@pytest.mark.parametrize("call, head", [
    ("evaluate(1.0, st)", ""),
    ("functools.partial(evaluate, settings=st)(1.0)", "import functools\n"),
    ("pool.submit(evaluate, 1.0, st).result()", "from concurrent.futures import ThreadPoolExecutor\npool = ThreadPoolExecutor()\n"),
])
def test_a_dict_the_code_builds_and_hands_on_as_settings_is_not_the_studys_cell(call: str, head: str) -> None:
    src = head + OWN_SETTINGS.replace("CALL", call)
    assert _names({"simulate.py": src}) == []


def test_a_settings_dict_built_in_the_main_block_is_not_the_studys_cell() -> None:
    src = ('BASE = {"ref_level": 2.0}\n\n\ndef build(over):\n    st = dict(BASE)\n    st.update(over)\n    return st\n\n\n'
           'def run_trial(cell, trial_id=0):\n    return {"y": build({"rate": cell["rate"]})["ref_level"]}\n\n\n'
           'if __name__ == "__main__":\n    settings = build({"rate": 1.0})\n    print(settings["ref_level"])\n')
    assert _names({"simulate.py": src}) == []


def test_a_parameter_called_cell_that_is_only_handed_the_codes_own_dict_is_not_the_studys_cell() -> None:
    src = ('def check_point(cell):\n    return cell["seed_key"]\n\n\n'
           'def run_trial(cell, trial_id=0):\n    keys = [check_point({"design": d, "seed_key": k}) for d, k in [(1, 2)]]\n'
           '    return {"y": cell["rate"] * len(keys)}\n')
    assert _names({"simulate.py": src}) == []


def test_a_function_nothing_calls_is_not_handed_the_studys_cell() -> None:
    """A decision: a ``def f(cell)`` that no code calls is not read as FI's cell by its parameter's name alone (a function the
    entry point calls with its cell is, whatever its parameter is called)."""
    assert _names({"a.py": 'def f(cell):\n    return cell["missing"]\n'}) == []


RECORD_THEN_ROWS = '''\
def summarise(record, rows):
    c = record[0]["cell"]
    top = [c["score"] for c in rows]
    return c["rate"], top
'''
RECORD_THEN_ROWS_LAMBDA = '''\
def summarise(record, rows):
    c = record[0]["cell"]
    ordered = [sorted(c["score"], key=lambda f: c["score"][f]) for c in rows]
    return c["rate"], ordered
'''
RECORD_THEN_PICKED = '''\
def summarise(record, found, oks):
    c = record[0]["cell"]
    picked = [c for c, ok in zip(found, oks) if ok]
    return c["rate"], [c["score"] for c in picked]
'''


def test_a_name_that_held_the_cell_and_is_bound_again_over_other_rows_reads_those_rows() -> None:
    assert _names({"experiment.py": RECORD_THEN_ROWS}) == []
    assert _names({"experiment.py": RECORD_THEN_PICKED}) == []


def test_a_lambda_inside_a_comprehension_that_binds_the_name_again_reads_the_rows_too() -> None:
    assert _names({"experiment.py": RECORD_THEN_ROWS_LAMBDA}) == []


def test_the_cell_handed_to_a_helper_under_another_name_is_still_read() -> None:
    src = ('def build(cfg):\n    return cfg.get("rat", 1.0)\n\n\n'
           'def run_trial(cell, trial_id=0):\n    return {"y": build(cell)}\n')
    assert _names({"simulate.py": src}) == [("simulate.py", ("rat",))]


@pytest.mark.parametrize("handed", ['dict(cell, extra=1)', '{**cell, "extra": 1}'])
@pytest.mark.parametrize("param", ["cell", "opts"])
def test_a_copy_of_the_cell_with_settings_added_handed_to_a_helper_is_still_the_cell(handed: str, param: str) -> None:
    src = (f'def helper({param}):\n    return {param}.get("rat", 1.0)\n\n\n'
           f'def run_trial(cell, trial_id=0):\n    return {{"y": helper({handed})}}\n')
    assert _names({"simulate.py": src}) == [("simulate.py", ("rat",))]


GHOST_PLAN = {"constants": {"ghost": 1}, "optimisation": {
    "design_variables": [{"name": "x", "kind": "continuous", "low": 0, "high": 1}], "baseline": {"values": {"x": 0.5}}}}


@pytest.mark.parametrize("src", [
    # a class built with the cell: its __init__ is handed the cell
    "class Model:\n    def __init__(self, cell):\n        self.n = cell['ghost']\n\n\n"
    "def run_cell(cell):\n    return {'y': cell['x'] + Model(cell).n}\n",
    # the cell handed on with the function
    "import functools\n\n\ndef helper(cell):\n    return cell['ghost']\n\n\n"
    "def run_cell(cell):\n    return {'y': cell['x'] + functools.partial(helper, cell)()}\n",
    "from concurrent.futures import ThreadPoolExecutor\n\n\ndef helper(cell):\n    return cell['ghost']\n\n\n"
    "def run_cell(cell):\n    with ThreadPoolExecutor() as executor:\n"
    "        return {'y': cell['x'] + executor.submit(helper, cell).result()}\n",
])
def test_the_cell_followed_into_a_constructor_or_a_function_handed_on_is_still_read(src: str) -> None:
    assert [r.keys for r in gk.problems({"simulate.py": src}, GHOST_PLAN)] == [("ghost",)]


REBIND_OVER_CELLS = '''\
def collect(rows):
    c = rows[0]["cell"]
    out = [c["rate"]]
    for c in OVER:
        out.append(c.get("rat", 1.0))
    return out
'''


@pytest.mark.parametrize("over, before", [
    ('[r["cell"] for r in rows]', ""),
    ("cells", '    cells = [r["cell"] for r in rows]\n'),
])
def test_a_name_bound_again_over_a_list_of_the_studys_cells_still_holds_a_cell(over: str, before: str) -> None:
    src = REBIND_OVER_CELLS.replace("OVER", over)
    if before:
        src = src.replace("    out = [", before + "    out = [", 1)
    assert _names({"experiment.py": src}) == [("experiment.py", ("rat",))]


CONSTANT_DESIGN = {"_text": "Every run uses a declared reference level of 80 while the rate is swept."}
CONSTANT_OLD = 'def reference(cell):\n    base = float(cell.get("reference_level", 80.0))\n    return base\n'
CONSTANT_NEW = 'def reference(cell):\n    base = float(cell["rate"])\n    return base\n'


def test_the_repair_guard_reads_the_one_file_it_is_handed_the_same_way_after_any_other_check() -> None:
    """The guard against a repair that turns the plan's constant into the swept setting is handed one file: it fires on a
    helper nothing in that file calls, and it fires the same after the check has read other code (no state between calls)."""
    def fires() -> bool:
        return bool(gk.rejects({"model.py": CONSTANT_OLD}, {"model.py": CONSTANT_NEW}, PROTOCOL, CONSTANT_DESIGN))

    assert fires()
    sim = "from model import reference\n\n\ndef run_trial(cell, trial_id=0):\n    return {'y': reference(cell)}\n"
    gk.problems({"simulate.py": sim, "model.py": CONSTANT_OLD}, PROTOCOL, CONSTANT_DESIGN)
    assert fires()
    gk.problems({"other.py": "def run_trial(cell, trial_id=0):\n    return {'y': cell['rate']}\n"}, PROTOCOL, CONSTANT_DESIGN)
    assert fires()


# ---- a function is the one a call reaches, not every function of that name ---------------------------------------------

@pytest.mark.parametrize("head, call", [
    ("from helpers_a import helper\n", "helper(cell)"),
    ("import helpers_a as h\n", "h.helper(cell)"),
    ("from pkg import helpers_a\n", "helpers_a.helper(cell)"),
])
def test_a_function_of_the_same_name_in_another_file_is_not_handed_the_cell(head: str, call: str) -> None:
    files = {"simulate.py": f"{head}\n\ndef run_cell(cell):\n    return {{'y': {call}}}\n",
             "pkg/helpers_a.py": "def helper(cfg):\n    return cfg['rate']\n",
             "pkg/helpers_b.py": "def helper(cfg):\n    return cfg['rat']\n"}
    assert _names(files) == []
    # the function the call reaches is still read
    files["pkg/helpers_a.py"] = "def helper(cfg):\n    return cfg['rat']\n"
    assert _names(files) == [("pkg/helpers_a.py", ("rat",))]


def test_a_class_of_the_same_file_that_is_not_built_with_the_cell_is_not_handed_it() -> None:
    src = ("class Kept:\n    def __init__(self, cfg):\n        self.v = cfg['rate']\n\n\n"
           "class Other:\n    def __init__(self, cfg):\n        self.v = cfg['rat']\n\n\n"
           "def run_cell(cell):\n    return {'y': Kept(cell).v + Other({'rat': 1}).v}\n")
    assert _names({"simulate.py": src}) == []
    assert _names({"simulate.py": src.replace("Kept(cell)", "Other(cell)")}) == [("simulate.py", ("rat",))]


@pytest.mark.parametrize("cls, call", [
    # a method's receiver is its first parameter whatever it is called
    ("class Model:\n    def run(this, cfg):\n        return cfg.get('rat', 1.0)\n", "Model().run(cell)"),
    ("class Model:\n    def __init__(this, cfg):\n        this.v = cfg.get('rat', 1.0)\n", "Model(cell).v"),
    ("class Model:\n    @classmethod\n    def run(klass, cfg):\n        return cfg.get('rat', 1.0)\n", "Model.run(cell)"),
    # a static method has none, and a method called on its class is handed its receiver
    ("class Model:\n    @staticmethod\n    def run(cfg):\n        return cfg.get('rat', 1.0)\n", "Model.run(cell)"),
    ("class Model:\n    def run(self, cfg):\n        return cfg.get('rat', 1.0)\n", "Model.run(Model(), cell)"),
])
def test_the_cell_handed_to_a_method_reaches_the_parameter_after_the_receiver(cls: str, call: str) -> None:
    src = f"{cls}\n\ndef run_cell(cell):\n    return {{'y': {call}}}\n"
    assert _names({"simulate.py": src}) == [("simulate.py", ("rat",))]


@pytest.mark.parametrize("loop", [
    "for c in (cell,):\n        return {'y': c.get('rat', 1.0)}",
    "for c in [cell]:\n        return {'y': c.get('rat', 1.0)}",
    "for c in [dict(cell), {**cell, 'extra': 1}]:\n        return {'y': c.get('rat', 1.0)}",
    "return {'y': [c.get('rat', 1.0) for c in (cell,)]}",
    "return {'y': [sorted(c, key=lambda k: c.get('rat', 1.0)) for c in [cell]]}",
])
def test_a_name_bound_again_over_a_literal_that_holds_the_cell_still_holds_it(loop: str) -> None:
    src = f"def run_cell(cell):\n    c = cell\n    {loop}\n"
    assert _names({"simulate.py": src}) == [("simulate.py", ("rat",))]


@pytest.mark.parametrize("over", ["sorted(cells)", "list(cells)", "cells[1:]", "[*cells]", "reversed(cells)"])
def test_a_name_bound_again_over_the_studys_cells_rearranged_still_holds_a_cell(over: str) -> None:
    src = REBIND_OVER_CELLS.replace("OVER", over).replace("    out = [", '    cells = [r["cell"] for r in rows]\n    out = [', 1)
    assert _names({"experiment.py": src}) == [("experiment.py", ("rat",))]


HANDED_ON = '''\
import threading
from concurrent.futures import ThreadPoolExecutor


def helper(cell):
    return cell.get("size_of_step", 1.0)


def run_cell(cell):
    return {"y": CALL}
'''
#: A name that shares a word with the study's setting but is not spelt like it: only a read of FI's cell judges it.
STEP_PLAN = {"grid": {"step_size": [1, 2]}}


def test_a_function_handed_on_without_the_cell_is_not_handed_the_cell() -> None:
    src = HANDED_ON.replace("CALL", 'cell["step_size"] + sum(map(helper, [{"step_size": 1}]))')
    assert _names({"simulate.py": src}, STEP_PLAN) == []


@pytest.mark.parametrize("copy", ["dict(cell, extra=1)", '{**cell, "extra": 1}', "dict(cell)", "{**cell}"])
def test_a_copy_of_the_cell_assigned_to_a_name_is_still_the_cell(copy: str) -> None:
    src = f'def run_trial(cell, trial_id=0):\n    clone = {copy}\n    return {{"y": clone.get("rat", 1.0)}}\n'
    assert _names({"simulate.py": src}) == [("simulate.py", ("rat",))]


@pytest.mark.parametrize("copy", ["dict(cell, extra=2)", '{**cell, "extra": 2}'])
def test_a_name_a_copy_of_the_cell_adds_itself_is_not_a_setting_the_study_lacks(copy: str) -> None:
    src = (f'def helper(opts):\n    return opts["extra"]\n\n\n'
           f'def run_trial(cell, trial_id=0):\n    clone = {copy}\n    return {{"y": clone["extra"] + helper({copy})}}\n')
    assert _names({"simulate.py": src}) == []


HELD_THEN_GIVEN = '''\
def helper(cfg):
    return cfg.get("size_of_step", 1.0)


def run_trial(cell, trial_id=0):
    settings = cell
BODY
'''


def test_a_name_given_a_dict_of_the_codes_own_after_it_held_the_cell_hands_no_cell_on() -> None:
    """FI adds no read of a helper the name hands its new dict to (the cell surely does not go there)."""
    body = '    settings = {"step_size": 1}\n    return {"y": helper(settings)}'
    assert _names({"simulate.py": HELD_THEN_GIVEN.replace("BODY", body)}, STEP_PLAN) == []


def test_a_settings_dict_the_module_writes_itself_is_not_the_studys_cell() -> None:
    """The exception for dicts named cell / setting / settings does not reach a name the code gives a dict of its own
    (made without the cell); the same name given FI's record cell is still read."""
    own = 'settings = {"rate": 1}\nprint(settings["rat"])\n\n\ndef run_cell(cell):\n    return {"y": cell["rate"]}\n'
    assert _names({"simulate.py": own}) == []
    again = own.replace('print(', 'settings = rows[0]["cell"]\nprint(', 1)
    assert _names({"simulate.py": again}) == [("simulate.py", ("rat",))]


@pytest.mark.parametrize("src", [
    # the cell itself read for the name a copy adds
    'def run_cell(cell):\n    return {**cell, "rate_hz": cell.get("rate_hz", 1.0)}\n',
    # a copy of another dict adds the name somewhere else in the code
    'BASE = {}\n\n\ndef other():\n    return dict(BASE, rate_hz=1.0)\n\n\ndef run_cell(cell):\n    return {"y": cell.get("rate_hz", 1.0)}\n',
])
def test_a_name_a_copy_adds_is_the_copys_own_only_on_that_copy(src: str) -> None:
    assert _names({"simulate.py": src}) == [("simulate.py", ("rate_hz",))]


@pytest.mark.parametrize("files", [
    {"simulate.py": "from helpers_a import helper as h\n\n\ndef run_cell(cell):\n    return {'y': h(cell)}\n",
     "helpers_a.py": "def helper(cfg):\n    return cfg.get('size_of_step', 1.0)\n"},
    {"simulate.py": "def helper(cfg):\n    return cfg.get('size_of_step', 1.0)\n\n\n"
                    "def run_cell(cell):\n    f = helper\n    return {'y': f(cell)}\n"},
])
def test_a_function_called_under_another_name_is_handed_the_cell(files: dict[str, str]) -> None:
    assert [k for _s, k in _names(files, STEP_PLAN)] == [("size_of_step",)]


# ---- a closure sees what its enclosing function gave a name --------------------------------------------------------------

@pytest.mark.parametrize("src", [
    # a copy's own name read in a closure, a lambda, two levels down
    'def run_cell(cell):\n    clone = dict(cell, rate_hz=1)\n    def helper():\n        return clone["rate_hz"]\n    return helper()\n',
    'def run_cell(cell):\n    clone = dict(cell, rate_hz=1)\n    f = lambda: clone["rate_hz"]\n    return f()\n',
    'def run_cell(cell):\n    clone = {**cell, "rate_hz": 1}\n    def outer():\n        def inner():\n            return clone["rate_hz"]\n'
    '        return inner()\n    return outer()\n',
    # a copy handed to a helper: its own name read in a closure of that helper
    'def helper(opts):\n    def inner():\n        return opts["rate_hz"]\n    return inner()\n\n\n'
    'def run_cell(cell):\n    return helper(dict(cell, rate_hz=1))\n',
])
def test_a_name_a_copy_adds_itself_is_its_own_in_a_closure_too(src: str) -> None:
    assert _names({"simulate.py": src}) == []


@pytest.mark.parametrize("src", [
    # the cell itself read in the closure for the name the copy adds
    'def run_cell(cell):\n    clone = dict(cell, rate_hz=1)\n    def helper():\n        return clone["rate_hz"] + cell["rate_hz"]\n    return helper()\n',
    # the closure binds the name itself to the plain cell
    'def run_cell(cell):\n    clone = dict(cell, rate_hz=1)\n    def helper():\n        clone = cell\n        return clone["rate_hz"]\n    return helper()\n',
])
def test_the_cell_read_in_a_closure_for_a_name_a_copy_adds_is_still_judged(src: str) -> None:
    assert _names({"simulate.py": src}) == [("simulate.py", ("rate_hz",))]


# ---- a call reaches the function a name bound once names, and nothing else ----------------------------------------------

TWO_RUNS = '''\
class Kept:
    def run(self, cfg):
        return cfg["rate"]

    def go(self, cell):
        return self.run(cell)


class Other:
    def run(self, cfg):
        return cfg.get("rate_hz", 1.0)


def run_cell(cell, model=None):
    CALL
'''


@pytest.mark.parametrize("call", [
    "return {'y': Kept().run(cell)}",
    "obj = Kept()\n    return {'y': obj.run(cell)}",
    "return {'y': Kept().go(cell)}",
    "return {'y': Kept.run(Kept(), cell)}",
])
def test_a_method_called_on_an_object_of_a_known_class_is_that_class_s_method(call: str) -> None:
    assert _names({"simulate.py": TWO_RUNS.replace("CALL", call)}) == []
    # the method the call reaches is still read
    caught = TWO_RUNS.replace("CALL", call).replace('cfg["rate"]', 'cfg.get("rat", 1.0)')
    assert _names({"simulate.py": caught}) == [("simulate.py", ("rat",))]


@pytest.mark.parametrize("src", [
    # a nested helper shadows the module's
    'def helper(cfg):\n    return cfg.get("rate_hz", 1.0)\n\n\n'
    'def run_cell(cell):\n    def helper(cfg):\n        return cfg["rate"]\n    return {"y": helper(cell)}\n',
    # a helper nested in another function is not the module's
    'def other():\n    def helper(cfg):\n        return cfg.get("rate_hz", 1.0)\n    return helper({})\n\n\n'
    'def helper(cfg):\n    return cfg["rate"]\n\n\ndef run_cell(cell):\n    return {"y": helper(cell)}\n',
])
def test_a_call_reaches_the_function_its_scope_sees_by_that_name(src: str) -> None:
    assert _names({"simulate.py": src}) == []


@pytest.mark.parametrize("read, want", [
    ('cfg.get("rat", 1.0)', [("simulate.py", ("rat",))]),
    ('opts.get("rate_hz", 1.0) if opts else cfg["rate"]', []),
])
def test_an_init_called_on_its_class_is_handed_its_receiver_as_the_first_argument(read: str, want: list) -> None:
    """``Base.__init__(self, cell)`` is a method called on its class, not a constructor: ``self`` is its first argument."""
    src = (f"class Base:\n    def __init__(self, cfg, opts=None):\n        self.v = {read}\n\n\n"
           "class Model(Base):\n    def __init__(self, cell):\n        Base.__init__(self, cell)\n\n\n"
           "def run_cell(cell):\n    return {'y': Model(cell).v}\n")
    assert _names({"simulate.py": src}) == want


@pytest.mark.timeout(30)
def test_two_scripts_that_import_a_class_from_each_other_end_the_check() -> None:
    files = {"simulate.py": "from b import Model\n\n\ndef run_cell(cell):\n    return {'y': Model().run(cell)}\n",
             "b.py": "from simulate import Model\n"}
    assert _names(files) == []


@pytest.mark.parametrize("head, call", [
    ("from models import Kept as K\n", "K.run(K(), cell)"),
    ("import models\n", "models.Kept.run(models.Kept(), cell)"),
])
def test_a_method_called_on_its_class_under_another_name_is_handed_its_receiver(head: str, call: str) -> None:
    files = {"models.py": 'class Kept:\n    def run(self, cfg, opts=None):\n        return opts.get("rate_hz", 1.0) if opts else cfg["rate"]\n',
             "simulate.py": f"{head}\n\ndef run_cell(cell):\n    return {{'y': {call}}}\n"}
    assert _names(files) == []


MODELS_RAT = 'class Kept:\n    def run(self, cfg):\n        return cfg.get("rat", 1.0)\n'


@pytest.mark.parametrize("files", [
    # a method a class inherits from a base of the code
    {"simulate.py": 'class Base:\n    def run(self, cfg):\n        return cfg.get("rat", 1.0)\n\n\nclass Kept(Base):\n    pass\n\n\n'
                    'class Other:\n    def run(self, cfg):\n        return cfg.get("rate_hz", 1.0)\n\n\n'
                    "def run_cell(cell):\n    return {'y': Kept().run(cell)}\n"},
    # a class of another script, by module or imported by name
    {"models.py": MODELS_RAT, "simulate.py": "import models\n\n\ndef run_cell(cell):\n    return {'y': models.Kept().run(cell)}\n"},
    {"models.py": MODELS_RAT, "simulate.py": "from models import Kept\n\n\ndef run_cell(cell):\n    return {'y': Kept().run(cell)}\n"},
])
def test_a_method_reached_through_a_base_or_another_script_is_read(files: dict[str, str]) -> None:
    assert [k for _s, k in _names(files)] == [("rat",)]


# ---- the single-binding rule: a call resolves through a name bound exactly once, else it reaches nothing ---------------
# Each input below was found by a review of an earlier cut of this check.

RATE_PLAN = {"grid": {"rate": [1, 2]}}
TWO_MODELS = ('class Kept:\n    def run(self, cfg):\n        return cfg.get("rate_hz", 1.0)\n\n'
              'class Other:\n    def run(self, cfg):\n        return cfg["rate"]\n')


def _flags(files: dict[str, str]) -> list[tuple[str, int, str]]:
    return sorted((r.script, r.line, k) for r in gk.problems(files, RATE_PLAN) for k in r.keys)


@pytest.mark.parametrize("files, want", [
    ({"a.py": 'class Kept:\n    def run(self, cfg):\n        return cfg["rate"]\n\nclass Other:\n    def run(self, cfg):\n'
              '        return cfg.get("rate_hz", 1.0)\n\ndef run_cell(cell):\n    return Kept().run(cell)\n'}, []),
    ({"a.py": 'def helper(cfg):\n    return cfg.get("rate_hz", 1.0)\n\ndef run_cell(cell):\n    def helper(cfg):\n'
              '        return cfg["rate"]\n    return helper(cell)\n'}, []),
    ({"a.py": 'def run_cell(cell):\n    clone = dict(cell, rate_hz=1)\n    def helper():\n        return clone["rate_hz"]\n'
              '    return helper()\n'}, []),
    # bound twice: no proof the closure does not see the cell (decision change: it was dropped before)
    ({"a.py": 'def run_cell(cell):\n    settings = cell\n    settings = {"rate": 1}\n    def helper():\n'
              '        return settings.get("rate_hz", 1.0)\n    return helper()\n'}, [("a.py", 5, "rate_hz")]),
], ids=["object-method", "lexical-shadowing", "copy-own-key-closure", "rebound-closure"])
def test_the_second_reviews_inputs_get_the_name_rules_verdict(files: dict[str, str], want: list) -> None:
    assert _flags(files) == want


@pytest.mark.parametrize("src", [
    'def helper(cfg):\n    return cfg.get("rate_hz", 1.0)\n\ndef helper(cfg):\n    return cfg["rate"]\n\n'
    'def run_cell(cell):\n    return {"y": helper(cell)}\n',
    TWO_MODELS + '\nKept = Other\n\ndef run_cell(cell):\n    return {"y": Kept().run(cell)}\n',
    'def helper(cfg):\n    return cfg.get("rate_hz", 1.0)\n\ndef make():\n    return lambda cfg: cfg["rate"]\n\n'
    'def run_cell(cell):\n    helper = make()\n    return {"y": helper(cell)}\n',
    'def a(cfg):\n    return cfg.get("rate_hz", 1.0)\n\ndef b(cfg):\n    return cfg["rate"]\n\n'
    'def run_cell(cell):\n    f = a\n    f = b\n    return {"y": f(cell)}\n',
    'def helper(cfg):\n    return cfg.get("rate_hz", 1.0)\n\ndef other(cfg):\n    return cfg["rate"]\n\ndef setup():\n'
    '    global helper\n    helper = other\n\ndef run_cell(cell):\n    setup()\n    return {"y": helper(cell)}\n',
], ids=["def-twice", "class-rebound", "local-rebinding", "alias-twice", "global-rebinding"])
def test_a_call_through_a_name_bound_more_than_once_adds_no_read(src: str) -> None:
    assert _flags({"s.py": src}) == []


# ---- what a call named partial or submit is, and what a call may do to a dict handed to it --------------------------------
# A call is read as handing its first argument the rest only when it is functools.partial (through its import) or the
# submit of an object bound once to a concurrent.futures executor; any other partial / submit is a call like any other.

RATE_HELPER = 'def helper(cfg):\n    return cfg.get("rate_hz", 1.0)\n\n'


@pytest.mark.parametrize("src", [
    'def submit(task, cfg):\n    return 1\n\n' + RATE_HELPER + 'def run_cell(cell):\n    return {"y": submit(helper, cell)}\n',
    'def partial(f, cfg):\n    return lambda: 1\n\n' + RATE_HELPER + 'def run_cell(cell):\n    return {"y": partial(helper, cell)()}\n',
    'class Queue:\n    def submit(self, f, cfg):\n        return 1\n\n' + RATE_HELPER
    + 'def run_cell(cell):\n    q = Queue()\n    return {"y": q.submit(helper, cell)}\n',
    'from mypool import ThreadPoolExecutor\n\n' + RATE_HELPER
    + 'def run_cell(cell):\n    with ThreadPoolExecutor() as pool:\n        return {"y": pool.submit(helper, cell).result()}\n',
    'from concurrent.futures import ThreadPoolExecutor\nfrom mypool import Other\n\n' + RATE_HELPER
    + 'def run_cell(cell, x=0):\n    pool = ThreadPoolExecutor()\n    if x:\n        pool = Other()\n'
      '    return {"y": pool.submit(helper, cell).result()}\n',
    'from functools import partial\npartial = lambda f, *a: (lambda: 1)\n\n' + RATE_HELPER
    + 'def run_cell(cell):\n    return {"y": partial(helper, cell)()}\n',
    RATE_HELPER + 'def run_cell(cell, queue=None):\n    return {"y": queue.submit(helper, cell)}\n',
], ids=["own-submit", "own-partial", "own-class-submit", "executor-not-concurrent-futures", "pool-bound-twice",
        "partial-bound-twice", "unknown-object-submit"])
def test_a_call_named_partial_or_submit_that_is_not_the_standard_one_hands_nothing_on(src: str) -> None:
    assert _flags({"s.py": src}) == []


@pytest.mark.parametrize("src", [
    'from functools import partial\n\n' + RATE_HELPER + 'def run_cell(cell):\n    return {"y": partial(helper, cell)()}\n',
    'import functools\n\n' + RATE_HELPER + 'def run_cell(cell):\n    return {"y": functools.partial(helper, cell)()}\n',
    'import concurrent.futures as cf\n\n' + RATE_HELPER
    + 'def run_cell(cell):\n    with cf.ProcessPoolExecutor() as pool:\n        return {"y": pool.submit(helper, cell).result()}\n',
    'from concurrent.futures import ThreadPoolExecutor\n\n' + RATE_HELPER
    + 'def run_cell(cell):\n    pool = ThreadPoolExecutor(2)\n    return {"y": pool.submit(helper, cell).result()}\n',
    'import concurrent.futures\n\n' + RATE_HELPER + 'def run_cell(cell):\n'
    '    with concurrent.futures.ThreadPoolExecutor() as pool:\n        return {"y": pool.submit(helper, cell).result()}\n',
], ids=["from-functools", "functools-module", "executor-alias-with", "executor-assigned", "executor-dotted"])
def test_functools_partial_and_an_executors_submit_hand_the_cell_to_the_function(src: str) -> None:
    assert [k for _s, _l, k in _flags({"s.py": src})] == ["rate_hz"]


def test_the_modules_own_dict_handed_only_to_calls_that_do_not_change_it_is_still_its_own() -> None:
    src = ('import json\nsettings = {"rate": 1}\nprint(len(settings), str(settings), repr(settings))\n'
           'print(isinstance(settings, dict), sorted(settings), list(settings), dict(settings), tuple(settings))\n'
           'print(json.dumps(settings))\nprint(settings["rat"])\n')
    assert _flags({"s.py": src}) == []


# ---- no read is judged because of what a variable is called -----------------------------------------------------------
# A dict is judged only when FI itself handed it to the code (the trial contract's entry point, FI's record of the cells)
# or the trace followed it there from one of those. A parameter, a loop variable or a module name called `cell` / `setting`
# / `settings` that FI never handed anything to is the code's own business.

ROW_PLAN = {"grid": {"mode": ["a", "b"], "batch": [1, 2]}}
#: ``summarise`` takes a row of results built by ``read_row`` (the parameter is called ``cell`` and is not a setting);
#: ``pick(cell)`` is a call of something FI cannot name, which carries FI's cell.
RESULTS_AS_CELL = '''\
TABLE = {"a": len, "b": str}


def read_row(batch):
    return {"status": 1, "verdict": "ok", "batch_rat": batch}


def summarise(cell):
    if cell["status"] == 0:
        return "none"
    return cell.get("batch_rat", 1.0) and cell["verdict"]


def run_cell(cell):
    pick = TABLE[cell["mode"]]
    value = pick(cell)
    row = read_row(cell["batch"])
    return {"y": value, "text": summarise(row)}
'''


def test_a_parameter_called_cell_that_holds_results_is_not_judged_even_beside_a_call_fi_cannot_follow() -> None:
    """The fault of a live study: ``anomaly_mark(cell, ...)`` and ``apply_bar(cell, ...)`` took result rows, and one call of
    a function chosen at run time that carried FI's cell made every parameter called ``cell`` a setting."""
    assert _names({"simulate.py": RESULTS_AS_CELL}, ROW_PLAN) == []
    # the cell FI handed over is still judged where it is read, however the call that carries it is made
    wrong = RESULTS_AS_CELL.replace('cell["batch"]', 'cell["batc"]')
    assert _names({"simulate.py": wrong}, ROW_PLAN) == [("simulate.py", ("batc",))]


@pytest.mark.parametrize("src", [
    # a function FI is not told the call of: by a string, handed on as a value, a thread's target
    'def helper(cell):\n    return cell.get("batch_x", 1.0)\n\n\ndef run_cell(cell):\n    return {"y": globals()["helper"](cell)}\n',
    'def helper(cell):\n    return cell.get("batch_x", 1.0)\n\n\ndef run_cell(cell):\n    return {"y": list(map(helper, [cell]))}\n',
    ('import threading\n\n\ndef helper(cell):\n    return cell.get("batch_x", 1.0)\n\n\ndef run_cell(cell):\n'
     '    threading.Thread(target=helper, args=(cell,)).start()\n    return {"y": 1}\n'),
    # a dict the code builds or fills itself, whatever it is called
    'def run_cell(cell):\n    settings = {}\n    settings.update(cell)\n    return {"y": settings.get("batch_x", 1.0)}\n',
    'def model(settings):\n    return settings.get("batch_x", 1.0)\n\n\ndef run_cell(cell):\n    return {"y": model({"a": 1})}\n',
    'def run_cell(cell):\n    rows = [{"batch_x": 1}]\n    return {"y": [c.get("batch_x", 1.0) for c in rows]}\n',
    'def run_cell(cell):\n    rows = [{"batch_x": 1}]\n    return {"y": [cell.get("batch_x", 1.0) for cell in rows]}\n',
], ids=["by-string", "map", "thread", "filled-after", "own-dict", "rows", "rows-named-cell"])
def test_a_read_FI_has_not_followed_the_cell_to_is_not_judged_by_the_name_of_the_dict(src: str) -> None:
    assert _names({"simulate.py": src}, ROW_PLAN) == []


def test_a_flag_says_what_makes_fi_take_the_dict_for_the_studys_own_setting() -> None:
    entry = 'def run_cell(cell):\n    return {"y": cell["batc"]}\n'
    helper = ('def level(cfg):\n    return cfg["batc"]\n\n\ndef run_cell(cell):\n    return {"y": level(cell)}\n')
    record = 'import json\nrecord = json.load(open("t.json"))\nfor e in record["cells"]:\n    print(e["cell"]["batc"])\n'
    for src, words in ((entry, "the first argument of every trial"), (helper, "handed on to it by the call at line 6"),
                       (record, "`cell` field of an entry of FI's record")):
        found = gk.problems({"a.py": src}, ROW_PLAN)
        assert [r.keys for r in found] == [("batc",)], src
        text = found[0].says(["mode", "batch"])
        assert "FI takes this dict for the study's own setting because" in text and words in text, text


@pytest.mark.parametrize("src", [
    # a function called through a table: the cell surely reaches one of the functions the table lists
    ('def level(cell):\n    return cell.get("batc", 1.0)\n\n\nCHECKS = {"a": (level, {"batch"})}\n\n\ndef run_cell(cell):\n'
     '    for _name, (fn, _need) in CHECKS.items():\n        fn(cell)\n    return {"y": 1}\n'),
    ('def level(cell):\n    return cell.get("batc", 1.0)\n\n\nTABLE = {"a": level}\n\n\ndef run_cell(cell):\n'
     '    return {"y": TABLE["a"](cell)}\n'),
    # the variable of a loop over copies of the cell kept in a list
    ('def analyse(record):\n    rows = []\n    for e in record["cells"]:\n        row = dict(e["cell"])\n'
     '        row["y"] = 1\n        rows.append(row)\n    for row in rows:\n        print(row.get("batc", 1.0))\n'),
    'def run_cell(cell):\n    for c in [cell]:\n        print(c.get("batc", 1.0))\n',
], ids=["table-loop", "table-key", "list-of-copies", "loop-over-cell"])
def test_the_cell_followed_through_a_table_a_list_or_a_loop_is_still_read(src: str) -> None:
    assert _names({"simulate.py": src}, ROW_PLAN) == [("simulate.py", ("batc",))]


def test_a_function_only_called_by_name_is_not_one_a_call_through_a_variable_reaches() -> None:
    src = ('def other(cell):\n    return cell.get("batc", 1.0)\n\n\ndef run_cell(cell):\n    fn = len\n    fn(cell)\n'
           '    return {"y": other({"a": 1})}\n')
    assert _names({"simulate.py": src}, ROW_PLAN) == []


@pytest.mark.asyncio
async def test_with_the_coding_agent_a_misread_name_is_its_to_repair_until_it_has_no_round_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In agent mode the repair goes to the agent's round (the request names the check that asked). With no round left
    nothing is asked: the reading is recorded as with the chat writer's code, and the quest goes on."""
    from core.agent_build import RepairForAgent

    eng, asked = _engine(tmp_path, monkeypatch, ["{}"])
    eng._repairs_go_to = "agent"
    with pytest.raises(RepairForAgent) as sent:
        await eng._static_gate({})
    assert sent.value.check == "execute_reflect:grid_keys" and asked == []
    eng._no_agent_round_after = True
    assert await eng._static_gate({}) is None and asked == []
    record = json.loads((eng.quest_root / "needs" / "grid_keys_check.json").read_text(encoding="utf-8"))
    assert record["reads"][0]["names"] == ["rate_hz", "freq"]
    assert [(p["check"], p["source"]) for p in eng._cannot_repair_problems()] == [("grid_keys", "read")]
    assert eng._cannot_repair_stop() is None
