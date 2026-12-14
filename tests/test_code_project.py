"""code/ is a project that runs on its own: README, requirements, run.py (and study.json for the trial contract)."""
import json
import subprocess
import sys

from core import attempt_records, code_project, trial_runner
from core.code_project import _drain

SIMULATE = '''
def run_trial(cell, trial_id, seed):
    return {"seed": float(seed), "x": float(cell["n"]) * 2}
'''
ANALYSIS = '''
import json, os
data = json.load(open(os.environ["FI_TRIALS"]))
seeds = {c["key"]: c["metrics"]["seed"]["values"] for c in data["cells"]}
print("RESULT_JSON: " + json.dumps({"seeds": seeds, "raw": os.environ["FI_RAW_DIR"]}))
open("out.txt", "w").write("done")
'''
PROTOCOL = {"grid": {"n": [1, 2]}, "runs_per_setting": 3, "thresholds": {}}


def _quest(tmp_path, *, two=True):
    root = tmp_path / "q"
    (root / "code").mkdir(parents=True)
    (root / "code" / "experiment.py").write_text(ANALYSIS if two else "print('hi')\n", encoding="utf-8")
    if two:
        (root / "code" / "simulate.py").write_text(SIMULATE, encoding="utf-8")
    return root


def _run(root):
    return subprocess.run([sys.executable, "run.py"], cwd=root / "code", capture_output=True, text=True, timeout=120)


def test_writes_project_files_and_run_py_matches_fi_seeds(tmp_path):
    root = _quest(tmp_path)
    written = code_project.refresh(root, deps=["numpy"], protocol=PROTOCOL, title="T", question="Does n matter?")
    assert set(written) == {"README.md", "requirements.txt", "run.py", "study.json"}
    readme = (root / "code" / "README.md").read_text(encoding="utf-8")
    assert "python run.py" in readme and "Does n matter?" in readme and "simulate.py" in readme
    done = _run(root)
    assert done.returncode == 0, done.stderr
    assert (root / "run_output" / "out.txt").read_text() == "done"
    assert not (root / "code" / "out.txt").exists() and not (root / "raw").exists()
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT_JSON: ")][-1]
    result = json.loads(line[len("RESULT_JSON: "):])
    assert result["raw"] == "raw"
    for key, seeds in result["seeds"].items():
        assert seeds == [float(trial_runner.trial_seed(0, key, t)) for t in range(3)]


def test_idempotent_and_follows_the_scripts(tmp_path):
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert code_project.refresh(root, deps=[], protocol=PROTOCOL) == []
    code_project.refresh(root, deps=[], protocol={**PROTOCOL, "runs_per_setting": 5})
    assert json.loads((root / "code" / "study.json").read_text())["runs_per_setting"] == 5


def test_a_file_the_person_edited_is_left_alone(tmp_path):
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    readme = root / "code" / "README.md"
    readme.write_text("my own notes\n", encoding="utf-8")
    written = code_project.refresh(root, deps=["scipy"], protocol=PROTOCOL, title="New title")
    assert "README.md" not in written and readme.read_text() == "my own notes\n"
    assert "scipy" in (root / "code" / "requirements.txt").read_text()


def test_a_file_fi_never_wrote_is_left_alone(tmp_path):
    root = _quest(tmp_path, two=False)
    (root / "code" / "README.md").write_text("theirs\n", encoding="utf-8")
    written = code_project.refresh(root, deps=[], protocol=None)
    assert "README.md" not in written and (root / "code" / "README.md").read_text() == "theirs\n"
    assert {"requirements.txt", "run.py"} <= set(written) and not (root / "code" / "study.json").exists()


def test_one_script_quest_runs_alone(tmp_path):
    root = _quest(tmp_path, two=False)
    code_project.refresh(root, deps=[], protocol=None)
    done = _run(root)
    assert done.returncode == 0 and "hi" in done.stdout


def test_requirements_add_imported_packages_the_list_lacks(tmp_path):
    root = _quest(tmp_path, two=False)
    (root / "code" / "experiment.py").write_text(
        "import json, helper\nimport numpy as np\nfrom sklearn.linear_model import Ridge\n"
        "from mpl_toolkits.mplot3d import Axes3D\ntry:\n    import fancy\nexcept ImportError:\n    fancy = None\n",
        encoding="utf-8")
    (root / "code" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    code_project.refresh(root, deps=["numpy>=1.24"], protocol=None)
    lines = (root / "code" / "requirements.txt").read_text().split()
    assert lines == ["numpy>=1.24", "scikit-learn"]


def test_requirements_use_the_shared_name_table_and_read_sub_folders(tmp_path):
    root = _quest(tmp_path, two=False)
    (root / "code" / "experiment.py").write_text(
        "import cv2\nfrom google.protobuf import message\nimport ruamel.yaml\n", encoding="utf-8")
    (root / "code" / "lib").mkdir()
    (root / "code" / "lib" / "filters.py").write_text("from skimage import filters\n", encoding="utf-8")
    (root / "code" / "mypkg").mkdir()
    (root / "code" / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "code" / "mypkg" / "optuna.py").write_text("import optuna\n", encoding="utf-8")
    code_project.refresh(root, deps=["opencv-python-headless"], protocol=None)
    # cv2 is the listed headless build, not a second opencv-python; google.protobuf is protobuf, not "google";
    # ruamel.yaml is its own dotted name, not "ruamel"; mypkg/optuna.py wraps the optuna library, it is not it.
    assert (root / "code" / "requirements.txt").read_text().split() == [
        "opencv-python-headless", "protobuf", "ruamel.yaml", "optuna", "scikit-image"]


def test_a_script_in_a_sub_folder_imports_its_neighbours_not_packages(tmp_path):
    root = _quest(tmp_path, two=False)
    (root / "code" / "experiment.py").write_text("import numpy\nimport optuna\n", encoding="utf-8")
    (root / "code" / "tools").mkdir()
    (root / "code" / "tools" / "cli.py").write_text("import helpers\n", encoding="utf-8")
    (root / "code" / "tools" / "helpers.py").write_text("x = 1\n", encoding="utf-8")
    (root / "code" / "utils").mkdir()
    (root / "code" / "utils" / "optuna.py").write_text("x = 1\n", encoding="utf-8")
    code_project.refresh(root, deps=["numpy"], protocol=None)
    # tools/cli.py's helpers is tools/helpers.py; utils/optuna.py does not hide the library experiment.py imports.
    assert (root / "code" / "requirements.txt").read_text().split() == ["numpy", "optuna"]


def test_requirements_start_from_the_installed_list_and_still_add_what_the_scripts_import(tmp_path):
    root = _quest(tmp_path, two=False)
    (root / "code" / "experiment.py").write_text("import numpy\nimport scipy\n", encoding="utf-8")
    code_project.record_installed(root, ["numpy==1.0"])
    code_project.refresh(root, deps=["made-up-name"], protocol=None)
    assert (root / "code" / "requirements.txt").read_text().split() == ["numpy==1.0", "scipy"]


def test_study_json_removed_when_the_simulation_leaves_the_trial_contract(tmp_path):
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    (root / "code" / "simulate.py").write_text("print('old style')\n", encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert not (root / "code" / "study.json").exists()


def test_split_off_run_py_does_not_run_the_simulation(tmp_path):
    root = _quest(tmp_path)
    (root / "code" / "simulate.py").write_text("open('simulated.txt', 'w').write('x')\n", encoding="utf-8")
    (root / "code" / "experiment.py").write_text("print('analysis only')\n", encoding="utf-8")
    written = code_project.refresh(root, deps=[], protocol=PROTOCOL, split=False)
    assert json.loads((root / "code" / "study.json").read_text()) == {"simulate": False} and "study.json" in written
    done = _run(root)
    assert done.returncode == 0 and "analysis only" in done.stdout, done.stderr
    assert not (root / "run_output" / "simulated.txt").exists()
    assert "It runs `experiment.py`." in (root / "code" / "README.md").read_text()


def test_nothing_is_written_without_an_experiment(tmp_path):
    (tmp_path / "q" / "code").mkdir(parents=True)
    assert code_project.refresh(tmp_path / "q", deps=[], protocol=None) == []


def test_run_py_reads_the_quests_data_and_leaves_its_results_alone(tmp_path):
    root = _quest(tmp_path, two=False)
    (root / "data").mkdir()
    (root / "data" / "in.txt").write_text("hello", encoding="utf-8")
    (root / "code" / "experiment.py").write_text("print(open('data/in.txt').read())\n", encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=None)
    done = _run(root)
    assert done.returncode == 0 and "hello" in done.stdout, done.stderr
    assert (root / "run_output" / "data" / "in.txt").is_file()


def test_a_failed_trial_leaves_no_values_and_is_counted(tmp_path):
    root = _quest(tmp_path)
    (root / "code" / "simulate.py").write_text(
        "def run_trial(cell, trial_id, seed):\n"
        "    if trial_id == 1:\n        return {'x': True}\n"
        "    return {'x': 1.0, 'y': 2.0}\n", encoding="utf-8")
    (root / "code" / "experiment.py").write_text(
        "import json\nd = json.load(open('raw/trials.json'))\nprint(json.dumps(d['cells'][0]))\n", encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    done = _run(root)
    cell = json.loads(done.stdout.strip().splitlines()[-1])
    assert cell["ok"] == 2 and cell["failed"] == 1
    assert cell["metrics"]["x"]["values"] == [1.0, 1.0] and cell["metrics"]["y"]["count"] == 2


def test_generated_files_do_not_count_as_code_unless_edited(tmp_path):
    root = _quest(tmp_path)
    before = attempt_records.script_hashes(root)
    code_project.refresh(root, deps=["numpy"], protocol=PROTOCOL)
    assert set(attempt_records.script_hashes(root)) == set(before) | {"study.json"}
    (root / "code" / "README.md").write_text("mine\n", encoding="utf-8")
    assert "README.md" in attempt_records.script_hashes(root)


def test_a_lost_record_leaves_existing_files_alone(tmp_path):
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    (root / ".fi" / "code_project.json").write_text("{not json", encoding="utf-8")
    (root / "code" / "README.md").write_text("mine\n", encoding="utf-8")
    assert "README.md" not in code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert (root / "code" / "README.md").read_text() == "mine\n"


def test_a_record_write_failure_is_reported(tmp_path, monkeypatch, caplog):
    import logging

    root = _quest(tmp_path)
    (root / ".fi").mkdir()
    (root / ".fi" / "code_project.json").mkdir()  # a folder where the record file goes
    log = logging.getLogger("t")
    with caplog.at_level(logging.WARNING, logger="t"):
        code_project.refresh(root, deps=[], protocol=PROTOCOL, log=log)
    assert "code_project.json" in caplog.text


def test_pin_uses_installed_versions_and_keeps_what_it_cannot_resolve():
    import importlib.metadata as md

    out = code_project.pin(sys.executable, ["pytest", "not-a-real-package-xyz", "numpy>=1 ; python_version>'3'"])
    assert out[0] == f"pytest=={md.version('pytest')}"
    assert out[1] == "not-a-real-package-xyz" and out[2].startswith("numpy>=1")


def test_requirements_use_the_pinned_installed_list(tmp_path):
    root = _quest(tmp_path)
    code_project.record_installed(root, ["numpy==1.2.3"])
    code_project.refresh(root, deps=["numpy"], protocol=PROTOCOL)
    assert (root / "code" / "requirements.txt").read_text().split() == ["numpy==1.2.3"]


def _git_available():
    import shutil

    return shutil.which("git") is not None


def test_each_change_is_one_commit_and_one_changelog_entry(tmp_path):
    import pytest

    if not _git_available():
        pytest.skip("git not installed")
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert code_project.record_change(root, "code written") is True
    assert code_project.record_change(root, "again, nothing changed") is False
    (root / "code" / "experiment.py").write_text("print('v2')\n", encoding="utf-8")
    assert code_project.record_change(root, "added what a refine asked for: X") is True
    log = subprocess.run(["git", "log", "--format=%s"], cwd=root / "code", capture_output=True, text=True).stdout.split("\n")
    assert [ln for ln in log if ln] == ["added what a refine asked for: X", "code written"]
    text = (root / "code" / "CHANGELOG.md").read_text()
    assert text.count("## ") == 2 and "experiment.py" in text
    first = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=root / "code",
                           capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "checkout", first, "--", "experiment.py"], cwd=root / "code", check=True, capture_output=True)
    assert "hi" in (root / "code" / "experiment.py").read_text() or "seeds" in (root / "code" / "experiment.py").read_text()


def test_history_and_changelog_are_not_code_for_the_attempt_hash(tmp_path):
    import pytest

    if not _git_available():
        pytest.skip("git not installed")
    root = _quest(tmp_path)
    before = attempt_records.script_hashes(root)
    code_project.record_change(root, "code written")
    assert attempt_records.script_hashes(root) == before


def test_an_edited_file_is_asked_about_once(tmp_path):
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert code_project.unasked_conflicts(root) == []
    (root / "code" / "run.py").write_text("# mine\n", encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert code_project.unasked_conflicts(root) == ["run.py"]
    code_project.mark_asked(root, ["run.py"])
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert code_project.unasked_conflicts(root) == []
    assert (root / "code" / "run.py").read_text() == "# mine\n"
    (root / "code" / "run.py").unlink()  # deleting it lets FI write its own again
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert (root / "code" / "run.py").read_text().startswith('"""Runs this study')
    assert code_project.unasked_conflicts(root) == []


def test_verify_says_it_ran_in_a_clean_environment(tmp_path):
    root = _quest(tmp_path, two=False)
    code_project.refresh(root, deps=[], protocol=None)
    result = code_project.verify(root)
    assert result["ok"] is True, result
    assert result["status"] == "ran"
    assert json.loads((root / "needs" / "CODE_PROJECT_CHECK.json").read_text())["ok"] is True
    assert not (root / ".fi" / "project_check").exists()
    # run.py's own time, the install not counted, is kept with the code it ran: it is read only for that code
    assert 0 <= result["run_seconds"] <= result["seconds"] + 1 and result["code"] == code_project.code_digest(root)
    assert code_project.delivered_seconds(root) == result["run_seconds"]
    (root / "code" / "__pycache__").mkdir(exist_ok=True)
    (root / "code" / "__pycache__" / "x.pyc").write_bytes(b"0")  # a run's cache is not a change of the code
    assert code_project.delivered_seconds(root) == result["run_seconds"]
    (root / "code" / "run.py").write_text((root / "code" / "run.py").read_text() + "\n# edited\n", encoding="utf-8")
    assert code_project.delivered_seconds(root) is None


def test_verify_runs_the_project_without_fis_api_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SERVICE_API_KEY", "dummy")
    root = _quest(tmp_path, two=False)
    (root / "code" / "experiment.py").write_text(
        "import os\nif 'FAKE_SERVICE_API_KEY' in os.environ:\n    raise SystemExit('the key reached the project')\n",
        encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=None)
    result = code_project.verify(root)
    assert result["ok"] is True, result


def test_verify_warns_in_plain_words_when_it_does_not_run(tmp_path):
    root = _quest(tmp_path, two=False)
    (root / "code" / "experiment.py").write_text("raise SystemExit('boom in the script')\n", encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=None)
    result = code_project.verify(root)
    assert result["ok"] is False and "did NOT run" in result["says"] and "boom in the script" in result["says"]
    assert result["status"] == "failed"


_RERUN_RUN_PY = """import json, os, sys
os.makedirs("../run_output/data/results", exist_ok=True)
doc = {"schema": "fi.derived/v1", "derived": {"r1": {"role": "result", "by": "derive_r1", "status": "ok"}},
       "figures": [{"id": "fig1", "status": "ok"}, {"id": "fig2", "status": FIG2}], "fi_faults": []}
json.dump(doc, open("../run_output/data/results/derived.json", "w"))
print("RESULT_JSON: " + json.dumps({"a": 1}) if PRINT else "no result")
sys.exit(1)
"""


def _rerun_quest(tmp_path, *, fig2="failed", printed=True, fis=True):
    from core import analysis_frame

    root = tmp_path / "q"
    (root / "code").mkdir(parents=True)
    (root / "code" / "requirements.txt").write_text("", encoding="utf-8")
    (root / "code" / "experiment.py").write_text(analysis_frame.EXPERIMENT_HEAD + chr(10) if fis else "print('x')" + chr(10), encoding="utf-8")
    (root / "code" / "run.py").write_text(
        _RERUN_RUN_PY.replace("FIG2", repr(fig2)).replace("PRINT", repr(printed)), encoding="utf-8")
    return root


def test_verify_says_the_results_reproduced_when_only_a_figure_was_not_drawn(tmp_path):
    result = code_project.verify(_rerun_quest(tmp_path))
    assert result["ok"] is True and result["status"] == "ran_figures_failed", result
    assert "did NOT run" not in result["says"] and "reproduced the results" in result["says"]
    assert "`fig2` not drawn, as in the run" in result["says"]
    # run.py ran to its end (the analysis records a figure it cannot draw and goes on): its time is a whole run and counts
    root = tmp_path / "q"
    assert isinstance(result.get("run_seconds"), float) and result["run_seconds"] >= 0
    assert code_project.delivered_seconds(root) == result["run_seconds"]


def test_verify_still_says_it_did_not_run_when_the_rerun_gave_no_results(tmp_path):
    for name, kwargs in (("noline", {"printed": False}), ("notfi", {"fis": False})):  # no RESULT line / not FI's analysis
        result = code_project.verify(_rerun_quest(tmp_path / name, **kwargs))
        assert result["ok"] is False and result["status"] == "failed" and "did NOT run" in result["says"], result
    # a figure that is fine but exit 1 is not "only a figure failed"
    result = code_project.verify(_rerun_quest(tmp_path / "ok", fig2="ok"))
    assert result["ok"] is False and "did NOT run" in result["says"], result


def test_verify_reports_a_run_cut_off_by_the_time_limit_as_not_finished(tmp_path):
    root = _quest(tmp_path, two=False)
    (root / "code" / "experiment.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=None)
    result = code_project.verify(root, run_timeout_s=3)
    assert result["ok"] is False and result["status"] == "not_finished", result
    assert "did NOT run" not in result["says"]
    assert "still running after 3 s" in result["says"] and "not a failure" in result["says"]
    assert json.loads((root / "needs" / "CODE_PROJECT_CHECK.json").read_text())["status"] == "not_finished"
    assert not (root / ".fi" / "project_check").exists()


def test_the_web_zip_leaves_out_run_output(tmp_path):
    import io
    import zipfile

    __import__("pytest").importorskip("fastapi")
    from fastapi.testclient import TestClient

    from web.server import make_app

    out = tmp_path / "out"
    q = out / "q1"
    (q / "code").mkdir(parents=True)
    (q / "code" / "run.py").write_text("x", encoding="utf-8")
    (q / "run_output").mkdir()
    (q / "run_output" / "big.bin").write_text("y", encoding="utf-8")
    body = TestClient(make_app(out)).get("/api/quests/q1/download")
    names = zipfile.ZipFile(io.BytesIO(body.content)).namelist()
    assert "code/run.py" in names and not any(n.startswith("run_output") for n in names)


def _engine_with_an_edited_file(tmp_path, *, ask):
    from core.config import Config, ExecutionConfig, KnowledgeConfig, OutputConfig, PausesConfig, ProviderConfig
    from core.engine import Engine

    cfg = Config(
        topic="t", title="t", provider=ProviderConfig(name="openai"),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60), knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "outputs"),
        pauses=PausesConfig(review="ask" if ask else "off"),
    )
    engine = Engine(cfg)
    engine.quest_root.mkdir(parents=True, exist_ok=True)
    (engine.quest_root / "code").mkdir(exist_ok=True)
    (engine.quest_root / "code" / "experiment.py").write_text("print('x')\n", encoding="utf-8")
    code_project.refresh(engine.quest_root, deps=[], protocol=None)
    (engine.quest_root / "code" / "README.md").write_text("mine\n", encoding="utf-8")
    code_project.refresh(engine.quest_root, deps=[], protocol=None)
    return engine


def test_an_interactive_quest_pauses_once_before_touching_an_edited_file(tmp_path):
    engine = _engine_with_an_edited_file(tmp_path, ask=True)
    seen = []
    engine._pause_for_human = lambda **kw: seen.append(kw)
    engine._ask_about_edited_project_files()
    assert len(seen) == 1 and seen[0]["kind"] == "code_project" and seen[0]["payload"]["files"] == ["README.md"]
    engine._ask_about_edited_project_files()  # resumed: the same file is not asked about again
    assert len(seen) == 1
    assert (engine.quest_root / "code" / "README.md").read_text() == "mine\n"


def test_a_quest_that_does_not_ask_keeps_the_file_and_says_so(tmp_path):
    engine = _engine_with_an_edited_file(tmp_path, ask=False)
    engine._pause_for_human = lambda **kw: (_ for _ in ()).throw(AssertionError("must not pause"))
    said = []
    engine._log = type("L", (), {"warning": lambda self, msg, *a: said.append(msg % a), "info": lambda *a, **k: None})()
    engine._ask_about_edited_project_files()
    assert any("code/README.md" in m for m in said)
    assert (engine.quest_root / "code" / "README.md").read_text() == "mine\n"


def test_rerunning_from_code_keeps_the_projects_history(tmp_path):
    import pytest

    from core import rerun_from

    if not _git_available():
        pytest.skip("git not installed")
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    code_project.record_change(root, "code written")
    rerun_from.back_up(root, "code")
    assert not (root / "code" / "experiment.py").exists()
    log = subprocess.run(["git", "log", "--format=%s"], cwd=root / "code", capture_output=True, text=True).stdout
    assert "code written" in log


def test_the_pause_kind_has_plain_advice():
    from core import todo

    decide, rec, alts = todo.advice("code_project")
    assert decide and rec and alts


def test_a_simulation_that_uses_a_process_pool_runs_from_run_py(tmp_path):
    root = _quest(tmp_path)
    (root / "code" / "simulate.py").write_text(
        "import multiprocessing as mp\n\ndef _sq(x):\n    return x * x\n\n"
        "def run_trial(cell, trial_id, seed):\n    with mp.Pool(2) as pool:\n"
        "        return {'seed': float(seed), 'x': float(sum(pool.map(_sq, [1, 2, cell['n']])))}\n", encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    done = _run(root)
    assert done.returncode == 0, done.stderr[-500:]
    trials = json.loads((root / "run_output" / "raw" / "trials.json").read_text())
    assert [c["ok"] for c in trials["cells"]] == [3, 3]


def test_run_py_stops_with_an_error_when_no_setting_produced_a_result(tmp_path):
    root = _quest(tmp_path)
    (root / "code" / "simulate.py").write_text(
        "def run_trial(cell, trial_id, seed):\n    raise RuntimeError('broken')\n", encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    done = _run(root)
    assert done.returncode != 0 and "no setting produced a result" in done.stderr


def test_a_failed_commit_leaves_no_changelog_entry_behind(tmp_path, monkeypatch):
    import pytest

    if not _git_available():
        pytest.skip("git not installed")
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    real = code_project._git

    def refuse_commit(code_dir, *args):
        if args and args[0] == "commit":
            return subprocess.CompletedProcess(args, 1, "", "hook said no")
        return real(code_dir, *args)

    monkeypatch.setattr(code_project, "_git", refuse_commit)
    for _ in range(3):
        assert code_project.record_change(root, "code written") is False
    assert not (root / "code" / "CHANGELOG.md").exists()
    monkeypatch.setattr(code_project, "_git", real)
    assert code_project.record_change(root, "code written") is True
    assert (root / "code" / "CHANGELOG.md").read_text().count("## ") == 1


def test_a_file_with_windows_line_endings_is_not_taken_for_an_edit(tmp_path):
    root = _quest(tmp_path)
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    path = root / "code" / "README.md"
    path.write_bytes(path.read_bytes().decode("utf-8").replace("\n", "\r\n").encode("utf-8"))
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert code_project.unasked_conflicts(root) == []


def test_a_commit_never_lands_in_a_repository_that_holds_the_quest_and_runs_no_hook(tmp_path):
    """code/ is written by the experiment's code: a hook planted in its history, or a history it broke, must not make FI
    run the hook or commit into a repository the quest folder happens to sit in (with whatever that one has uncommitted)."""
    import shutil

    if shutil.which("git") is None:
        return
    parent = tmp_path / "parent"
    parent.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=parent, check=True)
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "--allow-empty", "-m", "base"],
                   cwd=parent, check=True)
    (parent / "work.txt").write_text("not committed yet\n", encoding="utf-8")
    root = parent / "outputs" / "q"
    (root / "code").mkdir(parents=True)
    (root / "code" / "a.py").write_text("x = 1\n", encoding="utf-8")
    assert code_project.record_change(root, "first")
    hooks = root / "code" / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    (hooks / "pre-commit").write_text("#!/bin/sh\necho ran > HOOK_RAN\n", encoding="utf-8")
    (root / "code" / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert code_project.record_change(root, "second")
    assert not (root / "code" / "HOOK_RAN").exists()
    (root / "code" / ".git" / "HEAD").unlink()  # a history the code broke
    (root / "code" / "a.py").write_text("x = 3\n", encoding="utf-8")
    assert code_project.record_change(root, "third") is False
    log = subprocess.run(["git", "log", "--oneline"], cwd=parent, capture_output=True, text=True).stdout
    assert log.strip().endswith("base") and len(log.strip().splitlines()) == 1


def test_verify_stops_a_worker_the_run_started(tmp_path):
    import os
    import time

    import psutil

    root = _quest(tmp_path, two=False)
    pidfile = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(c.pid))\n"
        "time.sleep(120)\n"
    )
    (root / "code" / "experiment.py").write_text(script, encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=None)
    started = time.monotonic()
    result = code_project.verify(root, run_timeout_s=3)
    assert result["status"] == "not_finished", result
    assert time.monotonic() - started < 60
    pid = int(pidfile.read_text())
    for _ in range(50):
        if not psutil.pid_exists(pid):
            break
        time.sleep(0.1)
    assert not psutil.pid_exists(pid)


def test_verify_reports_an_early_crash_as_failed_even_if_a_worker_holds_the_pipes(tmp_path):
    root = _quest(tmp_path, two=False)
    script = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "raise SystemExit('crashed early')\n"
    )
    (root / "code" / "experiment.py").write_text(script, encoding="utf-8")
    code_project.refresh(root, deps=[], protocol=None)
    result = code_project.verify(root, run_timeout_s=3)
    assert result["status"] == "failed" and "did NOT run" in result["says"], result


def test_verify_defaults_to_the_same_limit_as_the_config():
    import inspect

    from core.config import ExecutionConfig

    default = inspect.signature(code_project.verify).parameters["run_timeout_s"].default
    assert default == ExecutionConfig().clean_check_timeout_s


class _StoppedRun:
    """A stopped process whose communicate() times out; its pipes record whether they were closed."""

    def __init__(self, stderr):
        self._exc_stderr = stderr
        self.stdout = _Pipe()
        self.stderr = _Pipe()

    def communicate(self, timeout=None):
        raise subprocess.TimeoutExpired(cmd="x", timeout=30, output=b"", stderr=self._exc_stderr)


class _Pipe:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_a_stopped_run_that_does_not_close_its_pipes_keeps_the_error_already_read():
    fake = _StoppedRun(b"Traceback: boom")
    assert _drain(fake) == "Traceback: boom"
    assert fake.stdout.closed and fake.stderr.closed


def test_a_stopped_run_with_no_error_text_read_returns_empty():
    fake = _StoppedRun(None)
    assert _drain(fake) == ""
    assert fake.stdout.closed and fake.stderr.closed


def _git_out(code, *args):
    return subprocess.run(["git", *args], cwd=code, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def test_a_refused_try_keeps_every_file_it_changed_and_never_overwrites_an_earlier_one(tmp_path):
    import shutil

    if shutil.which("git") is None:
        import pytest

        pytest.skip("git is not installed")
    code = tmp_path / "code"
    code.mkdir()
    (code / "a.py").write_text("x = 1\n", encoding="utf-8")
    (code / "b.py").write_text("y = 1\n", encoding="utf-8")
    assert code_project.record_change(tmp_path, "code written")
    files = {"a.py": "x = 2\n", "b.py": "y = 2\n"}
    assert code_project.keep_refused(tmp_path, "F..1.lock", files, "first")
    refs = _git_out(code, "for-each-ref", "--format=%(refname)", "refs/fi/refused/").split()
    assert refs == ["refs/fi/refused/F.1-lock"]
    assert _git_out(code, "show", f"{refs[0]}:a.py") == "x = 2"
    assert _git_out(code, "show", f"{refs[0]}:b.py") == "y = 2"
    # the same name again (a resume that numbers the try again): kept beside it, the first one untouched
    assert code_project.keep_refused(tmp_path, "F..1.lock", {"a.py": "x = 3\n"}, "second")
    assert _git_out(code, "log", "--format=%s", "-1", "refs/fi/refused/F.1-lock") == "first"
    assert _git_out(code, "show", "refs/fi/refused/F.1-lock-2:a.py") == "x = 3"
    assert _git_out(code, "status", "--porcelain") == ""


def test_a_left_over_index_does_not_carry_into_a_refused_try_without_history(tmp_path):
    import shutil

    if shutil.which("git") is None:
        import pytest

        pytest.skip("git is not installed")
    code = tmp_path / "code"
    code.mkdir()
    code_project._git(code, "init", "-q")
    stale = code / ".git" / "fi_refused.index"
    code_project._git(code, "update-index", "--add", "--info-only", "--cacheinfo",
                      "100644,e69de29bb2d1d6434b8b29ae775ad8c2e48c5391,stale.py", env_extra={"GIT_INDEX_FILE": str(stale)})
    assert stale.is_file()
    assert code_project.keep_refused(tmp_path, "F-1-1", {"a.py": "x = 2\n"}, "try")
    assert _git_out(code, "ls-tree", "--name-only", "refs/fi/refused/F-1-1").split() == [".fi_refused", "a.py"]
def test_every_version_of_the_code_that_runs_is_a_commit_and_an_unchanged_one_is_not(tmp_path):
    import asyncio
    import shutil

    import pytest

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    code = tmp_path / "code"
    code.mkdir()
    (code / "sim.py").write_text("x = 1\n", encoding="utf-8")
    runs = code_project.CodeRuns(tmp_path, node=lambda: "execute_reflect")

    def subjects():
        out = subprocess.run(["git", "log", "--format=%s"], cwd=code, capture_output=True, text=True, encoding="utf-8")
        return out.stdout.split("\n")[:-1]

    async def go():
        await runs.before_run()  # the first version
        await runs.before_run()  # the same code again: no commit
        (code / "sim.py").write_text("x = 2\n", encoding="utf-8")  # a repair, then its run
        await asyncio.gather(*(runs.before_run() for _ in range(6)))  # settings that start at once: one commit
        with runs.held():  # a step that commits each version itself
            (code / "sim.py").write_text("x = 3\n", encoding="utf-8")
            await runs.before_run()

    asyncio.run(go())
    assert subjects() == ["the code as it ran (execute_reflect)"] * 2
    out = subprocess.run(["git", "show", "HEAD:sim.py"], cwd=code, capture_output=True, text=True, encoding="utf-8")
    assert out.stdout == "x = 2\n"


def test_the_executor_records_the_code_before_it_runs(tmp_path):
    import asyncio

    from core.execution import VenvExecutor

    calls = []

    async def before():
        calls.append("before")

    ex = VenvExecutor()
    ex.before_run = before
    result = asyncio.run(ex.execute([sys.executable, "-c", "print('ran')"], cwd=tmp_path, timeout_s=60))
    assert calls == ["before"] and "ran" in result.stdout


def test_a_rewrite_of_the_same_size_and_time_is_still_committed_and_a_failed_commit_is_tried_again(tmp_path, monkeypatch):
    import asyncio
    import os
    import shutil

    import pytest

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    code = tmp_path / "code"
    code.mkdir()
    sim = code / "sim.py"
    sim.write_text("x = 1\n", encoding="utf-8")
    runs = code_project.CodeRuns(tmp_path, node=lambda: "execute")
    asyncio.run(runs.before_run())
    stamp = sim.stat()
    sim.write_text("x = 2\n", encoding="utf-8")  # same size; the clock put back to the same tick
    os.utime(sim, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    real = code_project.record_change
    monkeypatch.setattr(code_project, "record_change", lambda *a, **k: False)  # git could not commit this time
    asyncio.run(runs.before_run())
    monkeypatch.setattr(code_project, "record_change", real)
    asyncio.run(runs.before_run())  # the next run tries again
    out = subprocess.run(["git", "show", "HEAD:sim.py"], cwd=code, capture_output=True, text=True, encoding="utf-8")
    assert out.stdout == "x = 2\n"


def test_installs_and_probes_are_not_runs_of_the_code(tmp_path):
    import asyncio

    from core.execution import VenvExecutor

    calls = []

    async def before():
        calls.append("before")

    ex = VenvExecutor()
    ex.before_run = before
    asyncio.run(ex.install([], quest_root=tmp_path))  # nothing to install: no run at all
    asyncio.run(ex._run([sys.executable, "-c", "pass"], cwd=tmp_path, timeout_s=60))
    assert calls == []


def test_a_repair_commit_says_why_from_the_record(tmp_path):
    import asyncio
    import shutil
    import subprocess

    import pytest

    from core import changelog

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    code = tmp_path / "code"
    code.mkdir()
    old = "def trial(x):\n    return x\n\ndef other():\n    return 0\n"
    new = "def trial(x):\n    return x + 1\n\ndef other():\n    return 0\n"
    (code / "sim.py").write_text(old, encoding="utf-8")
    runs = code_project.CodeRuns(tmp_path, node=lambda: "execute")

    async def go():
        await runs.before_run()
        (code / "sim.py").write_text(new, encoding="utf-8")
        runs.describe(changelog.detail(stage="execute_reflect", attempt=2, fault="KeyError: 'k'",
                                       functions=changelog.changed_functions(old, new), patch="Key the result."))
        await runs.before_run()
        (code / "sim.py").write_text(new + "\n# edit\n", encoding="utf-8")
        await runs.before_run()  # a later commit does not repeat the earlier reason

    asyncio.run(go())

    def message(rev):
        return subprocess.run(["git", "log", "-1", "--format=%B", rev], cwd=code, capture_output=True, text=True,
                              encoding="utf-8").stdout.strip()

    assert message("HEAD~1") == ("the code as it ran (execute)\n\nStep: execute_reflect, attempt 2\n"
                                 "Fault: KeyError: 'k'\nFunctions changed: trial\nPatch: Key the result.")
    assert message("HEAD") == "the code as it ran (execute)"
    log = (code / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Fault: KeyError: 'k'" in log and "Functions changed: trial" in log


def test_a_refused_result_per_value_is_raised_as_FIs_typed_refusal(tmp_path):
    """run.py raises core.in_run.LevelsRefused for FI's refusal of a number per value (a plain TypeError before), so what
    reads the failure sees the type, not the wording."""
    root = _quest(tmp_path)
    (root / "code" / "simulate.py").write_text(
        'def run_trial(cell, trial_id, seed):\n    return {"g": {"a": 1.0, "z": 2.0}}\n', encoding="utf-8")
    protocol = {"grid": {"n": [1]}, "runs_per_setting": 1, "thresholds": {}, "in_each_run": {"mode": ["a", "b"]}}
    code_project.refresh(root, deps=[], protocol=protocol, title="T", question="q")
    assert "LevelsRefused: " in _run(root).stderr


# ---- the clean-environment check of a study that carries FI's own modules ----------------------------------------------------

def test_requirements_leave_out_the_modules_fi_writes_itself(tmp_path):
    """fi_frame.py imports FI's reader of the record where it is used; a study whose analysis is its own never gets that file,
    and it is not a package on PyPI, so it must not reach requirements.txt."""
    from core import skeleton

    code = tmp_path / "code"
    code.mkdir()
    (code / skeleton.RUNTIME_FILE).write_text("def f():\n    import fi_table\n    from fi_figure_calls import FigureCalls\n", encoding="utf-8")
    (code / "simulate.py").write_text("import numpy\nfrom fi_frame import Ctx\nimport fi_search\nimport fi_figures\nimport fi_core.oracle_forms\n", encoding="utf-8")
    lines = code_project.requirements_for(code, ["numpy"])
    assert lines == ["numpy"], lines
    assert {"fi_frame", "fi_table", "fi_figure_calls", "fi_search", "fi_figures", "fi_core"} <= code_project.fi_module_names()


def test_requirements_still_list_an_unknown_third_party_package(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    (code / "simulate.py").write_text("import fi_table\nimport somethingelse\n", encoding="utf-8")
    assert code_project.requirements_for(code, []) == ["somethingelse"]


def test_pip_error_keeps_the_error_lines_not_the_notices():
    stderr = ("ERROR: Could not find a version that satisfies the requirement fi_table (from versions: none)\n"
              "ERROR: No matching distribution found for fi_table\n\n"
              "[notice] A new release of pip is available: 24.0 -> 26.3\n"
              "[notice] To update, run: python.exe -m pip install --upgrade pip\n")
    said = code_project.pip_error(stderr)
    assert said.splitlines() == ["ERROR: Could not find a version that satisfies the requirement fi_table (from versions: none)",
                                 "ERROR: No matching distribution found for fi_table"]
    assert "notice" not in said
    # without an ERROR line every line but the notices is kept; nothing at all gives nothing
    assert code_project.pip_error("something odd\n[notice] new pip\n") == "something odd"
    assert code_project.pip_error(None) == "" and code_project.pip_error("[notice] only\n") == ""


def test_verify_reports_pips_error_when_the_install_fails(tmp_path, monkeypatch):
    root = _quest(tmp_path, two=False)
    code_project.refresh(root, deps=[], protocol=None)
    (root / "code" / "requirements.txt").write_text("fi_table\n", encoding="utf-8")
    real_run = subprocess.run
    pip_said = ("ERROR: No matching distribution found for fi_table\n" + "[notice] A new release of pip is available\n" * 6)

    def fake_run(cmd, *args, **kwargs):
        if len(cmd) > 4 and cmd[1:4] == ["-m", "pip", "install"]:
            return subprocess.CompletedProcess(cmd, 1, "", pip_said)  # no network: pip is mocked
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = code_project.verify(root)
    assert result["ok"] is False and result["status"] == "failed"
    assert "installing requirements.txt failed: ERROR: No matching distribution found for fi_table" in result["reason"]
    assert "notice" not in result["says"]


def test_an_earlier_runs_analysis_record_does_not_make_a_stopped_run_look_whole(tmp_path):
    # run.py stopped before the analysis (exit 1), and run_output still holds an earlier run's record of a figure not drawn:
    # that record is not this run's, so the run failed and its time is not kept.
    import os
    import time as _time

    root = _rerun_quest(tmp_path)
    stale = root / "run_output" / "data" / "results" / "derived.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"schema": "fi.derived/v1", "derived": {"r1": {"role": "result", "status": "ok"}},
                                 "figures": [{"id": "fig2", "status": "failed"}], "fi_faults": []}), encoding="utf-8")
    old = _time.time() - 3600
    os.utime(stale, (old, old))
    (root / "code" / "run.py").write_text(
        "import json, sys\nprint('RESULT_JSON: ' + json.dumps({'a': 1}))\nsys.exit(1)\n", encoding="utf-8")
    result = code_project.verify(root)
    assert result["status"] == "failed" and "run_seconds" not in result, result
    assert code_project.delivered_seconds(root) is None


def test_a_clean_run_with_fewer_trials_than_the_study_is_not_timed_as_a_whole_run(tmp_path):
    # A setting that failed in the clean run (but not in the study's own) makes its time no whole run.
    root = _rerun_quest(tmp_path)
    cells = lambda ok: {"schema": "fi.trials/v1", "cells": [{"key": "a=1", "ok": ok, "failed": 10 - ok}]}  # noqa: E731
    (root / "raw").mkdir()
    (root / "raw" / "trials.json").write_text(json.dumps(cells(10)), encoding="utf-8")
    run_py = (root / "code" / "run.py").read_text(encoding="utf-8")
    write = ("import os\nos.makedirs('../run_output/raw', exist_ok=True)\n"
             "open('../run_output/raw/trials.json', 'w').write(OKS)\n")
    (root / "code" / "run.py").write_text(write.replace("OKS", repr(json.dumps(cells(4)))) + run_py, encoding="utf-8")
    result = code_project.verify(root)
    assert result["status"] == "ran_figures_failed" and "run_seconds" not in result, result
    assert code_project.delivered_seconds(root) is None
    # The same trials as the study's own: a whole run, timed.
    (root / "code" / "run.py").write_text(write.replace("OKS", repr(json.dumps(cells(10)))) + run_py, encoding="utf-8")
    result = code_project.verify(root)
    assert isinstance(result.get("run_seconds"), float)
    assert code_project.delivered_seconds(root) == result["run_seconds"]


def test_records_an_earlier_clean_run_left_are_not_taken_for_this_runs(tmp_path):
    # An earlier clean run's records, written moments ago, are removed before this run: one there after it is its own.
    root = _rerun_quest(tmp_path)
    record = root / "run_output" / "data" / "results" / "derived.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"schema": "fi.derived/v1", "derived": {"r1": {"role": "result", "status": "ok"}},
                                  "figures": [{"id": "fig2", "status": "failed"}], "fi_faults": []}), encoding="utf-8")
    trials = root / "run_output" / "raw" / "trials.json"
    trials.parent.mkdir(parents=True)
    trials.write_text(json.dumps({"cells": [{"key": "a=1", "ok": 0, "failed": 3}]}), encoding="utf-8")
    run_py = (root / "code" / "run.py").read_text(encoding="utf-8")
    (root / "code" / "run.py").write_text(
        "import json, sys\nprint('RESULT_JSON: ' + json.dumps({'a': 1}))\nsys.exit(1)\n", encoding="utf-8")
    result = code_project.verify(root)
    assert result["status"] == "failed" and "run_seconds" not in result, result
    # a whole run of a script that runs no trials of FI's runner is timed, whatever an earlier run left
    trials.parent.mkdir(parents=True, exist_ok=True)
    trials.write_text(json.dumps({"cells": [{"key": "a=1", "ok": 0, "failed": 3}]}), encoding="utf-8")
    (root / "code" / "run.py").write_text(run_py, encoding="utf-8")
    result = code_project.verify(root)
    assert result["status"] == "ran_figures_failed" and isinstance(result.get("run_seconds"), float), result


def test_a_clean_run_is_whole_only_with_the_studys_own_trials(tmp_path):
    root = _rerun_quest(tmp_path)
    own = {"cells": [{"key": "a=1", "ok": 4, "failed": 6}]}
    (root / "raw").mkdir()
    (root / "raw" / "trials.json").write_text(json.dumps(own), encoding="utf-8")
    mine = root / "run_output" / "raw" / "trials.json"
    mine.parent.mkdir(parents=True)

    def whole(cells) -> bool:
        if cells is None:
            mine.unlink(missing_ok=True)
        else:
            mine.write_text(cells if isinstance(cells, str) else json.dumps({"cells": cells}), encoding="utf-8")
        return code_project._whole_run(root, 0.0)

    assert whole([{"key": "a=1", "ok": 4, "failed": 6}]), "as the study's own run came out: what a reader gets"
    assert not whole([{"key": "a=1", "ok": 4, "failed": 7}]), "a failure the study's own run did not have"
    assert not whole([{"key": "b=2", "ok": 10, "failed": 0}]), "not the study's setting"
    assert not whole(None), "the study ran FI's trials; this run wrote none"
    assert not whole([{"key": "a=1", "ok": "unknown", "failed": 0}]), "a count that is no number"
    assert not whole([{"key": "a=1", "ok": 4.5, "failed": 6}]), "a count that is no whole number"
    assert not whole('{"cells": [{"key": "a=1", "ok": Infinity, "failed": 0}]}'), "an infinite count: no error"
    assert not whole("not json")
    (root / "raw" / "trials.json").unlink()
    assert whole(None), "no trials either side: taken as it ran"
    assert not whole([{"key": "a=1", "ok": 9, "failed": 1}]), "no record of the study's own: none may fail"


TOP_SIMULATE = '''
def run_trial(cell, trial_id, seed):
    # each run tries a design of its own and returns its best value, its error and the design it was found at
    return {"peak_yield": float(cell["n"]) + trial_id, "peak_yield_error": 0.01, "peak_yield_design": float(trial_id)}
'''
TOP_ANALYSIS = '''
import json, os
import fi_extremes
data = fi_extremes.read()
groups = {k: [g["how"], g["value"], g["m"]] for k, g in data["peak_yield"]["groups"].items()}
print("RESULT_JSON: " + json.dumps({"env": os.environ["FI_EXTREMES"], "groups": groups}))
'''
TOP_PROTOCOL = {"grid": {"n": [1, 2]}, "runs_per_setting": 2, "thresholds": {},
                "metrics": [{"id": "peak_yield", "kind": "largest", "over": ["run"], "estimand": "e", "unit": "u"}]}


def test_run_py_writes_fis_value_of_a_declared_largest_before_the_analysis(tmp_path):
    root = _quest(tmp_path)
    (root / "code" / "simulate.py").write_text(TOP_SIMULATE, encoding="utf-8")
    (root / "code" / "experiment.py").write_text(TOP_ANALYSIS, encoding="utf-8")
    written = code_project.refresh(root, deps=[], protocol=TOP_PROTOCOL)
    assert "fi_extremes.py" in written
    study = json.loads((root / "code" / "study.json").read_text(encoding="utf-8"))
    assert [m["id"] for m in study["extremes_plan"]["metrics"]] == ["peak_yield"]
    assert "fi_extremes" not in (root / "code" / "requirements.txt").read_text(encoding="utf-8")
    done = _run(root)
    assert done.returncode == 0, done.stderr
    line = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT_JSON: ")][-1]
    result = json.loads(line[len("RESULT_JSON: "):])
    assert result["env"] == "raw/extremes.json"
    assert result["groups"] == {"n=1": ["at_least", 2.0, 2], "n=2": ["at_least", 3.0, 2]}
    # a plan without a largest gets no copy, and an old one FI wrote is removed
    code_project.refresh(root, deps=[], protocol=PROTOCOL)
    assert not (root / "code" / "fi_extremes.py").exists()
