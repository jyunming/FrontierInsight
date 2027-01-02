"""The library that draws the studied object (``core/drawing``) and the program that finds Blender for it.

Nothing here calls a model. Parts that need Blender are skipped without it (as the Docker tests are without a Linux
daemon). The record used for the planted faults is a stored one, made from a small made-up scene (a cart with three
crates and a pull to the right): ``tests/fixtures/drawing/cart_*``.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pytest
from PIL import Image

from core import study_runs
from core.drawing import check, closed, find, host, names, record, words
from core.proc_tree import ProcessTree

ROOT = Path(__file__).resolve().parent.parent
DRAWING = ROOT / "core" / "drawing"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "drawing"
FACTS = (FIXTURE / "cart_study.txt").read_text(encoding="utf-8")
SAYS = {"crate": 3, "F": "cart right"}


@pytest.fixture(autouse=True)
def _no_other_study(tmp_path, monkeypatch):
    """A render waits while a study's code is timed (core/study_runs.py): not for one that runs on this computer by chance."""
    monkeypatch.setattr(study_runs, "_folder", lambda: tmp_path / "signs")


# ------------------------------------------------------------------ the guide and the library hold the same names

def _defined(filename: str, cls: str | None = None) -> set[str]:
    """Top-level functions and names of a file, or the methods and ``self.x`` attributes of one class in it."""
    tree = ast.parse((DRAWING / filename).read_text(encoding="utf-8"))
    out: set[str] = set()
    if cls is None:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                out.add(node.name)
            elif isinstance(node, ast.Assign):
                out |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        return out
    for klass in (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls):
        for node in ast.walk(klass):
            if isinstance(node, ast.FunctionDef):
                out.add(node.name)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and getattr(node.value, "id", "") == "self":
                out.add(node.attr)
    return out


GUIDE = (DRAWING / "GUIDE.md").read_text(encoding="utf-8")


def test_every_name_the_guide_shows_can_be_used():
    shown = set(re.findall(r"\b[Pp]\.(\w+)", GUIDE)) | set(re.findall(r"\bV\.(\w+)", GUIDE))
    shown -= {"name"}  # "all as `P.name(...)`" stands for any of them
    assert shown
    assert shown <= names.ATTRIBUTES, f"the guide shows names a scene file cannot use: {sorted(shown - names.ATTRIBUTES)}"


def test_every_name_a_scene_file_may_use_is_in_the_guide():
    missing = [n for n in (*names.SCENE, *names.PAGE, *names.VIEW, *names.PLAIN) if not re.search(rf"\b{n}\b", GUIDE)]
    assert not missing, f"the guide does not say how to use: {missing}"


def test_every_name_the_guide_allows_is_in_the_library():
    scene = set().union(*(_defined(f) for f in ("parts.py", "nature.py", "living.py", "index.py", "view.py")))
    assert not set(names.SCENE) - scene, sorted(set(names.SCENE) - scene)
    assert not set(names.PAGE) - _defined("page.py", "Page"), sorted(set(names.PAGE) - _defined("page.py", "Page"))
    assert not set(names.VIEW) - _defined("view.py", "View"), sorted(set(names.VIEW) - _defined("view.py", "View"))


def test_the_full_example_of_the_guide_is_inside_the_closed_form():
    code = GUIDE.split("```python\n")[1].split("```")[0]
    assert closed.closed_form(code) == []


# ------------------------------------------------------------------ hostile scene files are refused before anything runs

_SCENE_END = '\n\nV = View(60, 40)\nCAPTION = "x"\nSAYS = {}\nWORDS = {}\n\n\ndef scene(P):\n    {body}\n\n\ndef page(p):\n    pass\n'


def _scene(body: str, head: str = "") -> str:
    return head + _SCENE_END.replace("{body}", body)


@pytest.mark.parametrize("what, text, said", [
    ("an import", _scene("pass", "import os"), "no import"),
    ("an import of the library", _scene("pass", "from os import path"), "no import"),
    ("a name that starts with two underscores", _scene("P.ball((0, 0, 0), 1, P.material('wood'), name=__import__('os').name)"), "starts with an underscore"),
    ("an attribute that starts with two underscores", _scene("x = P.__class__"), ".__class__ is not in the list"),
    ("a function name that starts with an underscore", _scene("pass", "def _hidden():\n    pass"), "starts with an underscore"),
    ("open", _scene("f = open('x')"), "'open' does not exist"),
    ("a call with **", _scene("P.ball((0, 0, 0), 1, P.material('wood'), **{'name': 'x'})"), "no **"),
    ("an attribute that is not in the guide", _scene("P.bpy"), ".bpy is not in the list"),
    ("a keyword that switches a check off", _scene("P.ball((0, 0, 0), 1, P.material('wood'), name='x', role='mark')"), "role= cannot be used"),
    ("a while loop", _scene("while True:\n        pass"), "while cannot be used"),
    ("a class", _scene("class K:\n        pass"), "classdef cannot be used"),
    ("a file that is not Python", "def (:", "not readable Python"),
])
def test_a_hostile_scene_file_is_refused(what, text, said):
    faults = closed.closed_form(text)
    assert any(said in f for f in faults), f"{what}: {faults}"


def test_a_plain_scene_file_is_not_refused():
    assert closed.closed_form((FIXTURE / "cart_scene.txt").read_text(encoding="utf-8")) == []


def test_the_two_harmless_import_lines_are_dropped_not_refused():
    text = _scene("pass", "import math\nfrom view import View")
    assert closed.closed_form(text) == []


def test_a_file_without_the_words_or_the_caption_is_refused():
    assert any("no WORDS" in f for f in closed.closed_form("V = View(60, 40)\n"))


# ------------------------------------------------------------------ faults planted in a stored record are named

def _stored(tmp_path: Path) -> dict:
    """The stored record, with its index picture copied beside the test's own files."""
    shutil.copy(FIXTURE / "cart.npz", tmp_path / "cart.npz")
    return json.loads((FIXTURE / "cart_scene.json").read_text(encoding="utf-8"))


def _check(rec: dict, tmp_path: Path, says=SAYS) -> list[str]:
    rec = copy.deepcopy(rec)
    rec["index"] = str(tmp_path / "cart")
    path = tmp_path / "record.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    return check.check(str(path), says)


def test_the_stored_record_has_no_fault(tmp_path):
    rec = _stored(tmp_path)
    assert _check(rec, tmp_path) == []
    assert record.unseen(rec) == []
    assert record.counts(rec, FACTS, {}) == []


def test_an_arrow_turned_the_wrong_way_is_named(tmp_path):
    rec = _stored(tmp_path)
    arrow = rec["arrows"][0]
    assert arrow["way"] == "right"
    arrow["start_mm"], arrow["end_mm"] = arrow["end_mm"], arrow["start_mm"]
    arrow["path"] = arrow["path"][::-1]
    assert "arrow 'F' does not point right" in _check(rec, tmp_path)


def test_words_cut_off_by_the_edge_of_the_page_are_named(tmp_path):
    rec = _stored(tmp_path)
    rec["words"][0]["box"][0] = -4.0
    assert [f for f in record.unseen(rec) if "cut off at the edge of the page" in f] == ["The words 'cart' are cut off at the edge of the page."]


def test_a_thing_that_is_hidden_is_named(tmp_path):
    rec = _stored(tmp_path)
    crates = next(g for g in rec["objects"] if g["name"] == "crate")
    crates["each"][0].update(visible=0.0, seen_mm2=0.0)
    assert "hidden: crate (no. 1 of 3)" in _check(rec, tmp_path)


def test_a_wrong_count_is_named_by_the_check_and_by_the_text(tmp_path):
    rec = _stored(tmp_path)
    assert "count: the text says 4 of crate, the drawing has 3" in _check(rec, tmp_path, {"crate": 4, "F": "cart right"})
    assert record.counts(rec, "A cart carries four crates.", {}) == ["The text says 4 crate, the picture has 3."]


def test_an_arrow_that_joins_the_wrong_things_is_named(tmp_path):
    rec = _stored(tmp_path)
    found = _check(rec, tmp_path, {"crate": 3, "F": "crate -> cart"})
    assert any("the study says crate -> cart" in f for f in found), found


# ------------------------------------------------------------------ the programs FI starts

def _stand_in(tmp_path: Path, name: str, body: str) -> Path:
    """A program that runs ``body`` (Python) and can be started like any program: a .cmd file on Windows, a script elsewhere."""
    program = tmp_path / f"{name}_program.py"
    program.write_text(body, encoding="utf-8")
    if os.name == "nt":
        launcher = tmp_path / f"{name}.cmd"
        launcher.write_text(f'@"{sys.executable}" "{program}" %*\r\n', encoding="utf-8")
    else:
        launcher = tmp_path / name
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{program}" "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
    return launcher


def test_a_program_that_runs_too_long_is_stopped_with_everything_it_started(tmp_path):
    beat = tmp_path / "beat.txt"
    grandchild = f"import time\nwhile True:\n    open(r'{beat}', 'w').write(str(time.time()))\n    time.sleep(0.2)\n"
    parent = f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {grandchild!r}])\ntime.sleep(120)\n"
    started = time.monotonic()
    out, late = host.child([sys.executable, "-c", parent], 3, str(tmp_path))
    assert late is True
    assert time.monotonic() - started < 60
    assert beat.exists(), "the program it started never ran: the test proves nothing"
    time.sleep(1.5)
    before = beat.stat().st_mtime
    time.sleep(1.0)
    assert beat.stat().st_mtime == before, "what the program started is still running"


def test_a_program_is_stopped_from_another_thread_with_all_it_started(tmp_path):
    """A study that no longer waits for its picture ends it at once, not after the program's own limit."""
    beat = (tmp_path / "beat.txt").as_posix()
    grandchild = f"import time\nwhile True:\n    open(r'{beat}', 'w').write(str(time.time()))\n    time.sleep(0.2)\n"
    parent = f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {grandchild!r}])\ntime.sleep(120)\n"
    stop = threading.Event()

    def when_it_runs():
        while not os.path.exists(beat):
            time.sleep(0.05)
        stop.set()

    threading.Thread(target=when_it_runs, daemon=True).start()
    began = time.monotonic()
    out, late = host.child([sys.executable, "-c", parent], 100, str(tmp_path), stop)
    assert late and time.monotonic() - began < 60
    time.sleep(0.5)
    last = Path(beat).read_text()
    time.sleep(1)
    assert Path(beat).read_text() == last, "what the program started is gone too"


def _ended(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_a_render_ends_with_the_agent_that_started_it_also_while_it_stands_still(tmp_path):
    """The agent is stopped with all it started, in the middle of a draft that stands still beside a timed run. On Linux the render,
    which leads a tree of its own, stayed for good."""
    beat = tmp_path / "pid.txt"
    render = f"import os, time\nopen(r'{beat}.new', 'w').write(str(os.getpid()))\nos.replace(r'{beat}.new', r'{beat}')\ntime.sleep(300)\n"
    agent = (f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nfrom core.drawing import host\nhost.being_timed = lambda: False\n"
             f"host.child([sys.executable, '-c', {render!r}], 200, {str(tmp_path)!r})\n")
    with ProcessTree([sys.executable, "-c", agent], stdin=subprocess.DEVNULL) as tree:
        for _ in range(1200):
            if beat.exists() or tree.proc.poll() is not None:
                break
            time.sleep(.05)
        assert beat.exists(), "the render never ran: the test proves nothing"
        pid = int(beat.read_text())
        assert not _ended(pid)
        psutil.Process(pid).suspend()
        tree.kill()
    for _ in range(200):
        if _ended(pid):
            break
        time.sleep(.05)
    gone = _ended(pid)
    if not gone:
        psutil.Process(pid).kill()
    assert gone


def test_only_on_linux_a_program_is_started_through_another_one(monkeypatch):
    for platform, through in (("win32", False), ("darwin", False), ("linux", True)):
        monkeypatch.setattr(host.sys, "platform", platform)
        made = host.ends_with_me(["blender", "-b"])
        monkeypatch.undo()
        assert made[-2:] == ["blender", "-b"] and (made[:-2] != []) is through
        assert not through or made[-3] == str(os.getpid())
    compile(host._ENDS_WITH_ME, "start", "exec")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="how Linux ends a program with the one who started it")
def test_a_render_whose_agent_is_gone_already_does_not_start(tmp_path):
    mark = tmp_path / "ran.txt"
    command = host.ends_with_me([sys.executable, "-c", f"open({str(mark)!r}, 'w')"])
    subprocess.run(command, check=True, timeout=60)
    assert mark.exists()
    mark.unlink()
    command[command.index(str(os.getpid()))] = "999999999"
    subprocess.run(command, check=True, timeout=60)
    assert not mark.exists()


def test_a_render_that_waits_for_another_one_can_be_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "blender_status", lambda *a, **k: ((Path("blender"), "5.3.0"), ""))
    monkeypatch.setattr(host, "child", lambda *a: pytest.fail("no render may start"))
    stop = threading.Event()
    with host.RENDER:
        threading.Timer(0.2, stop.set).start()
        assert host.render("scene.py", str(tmp_path / "r"), stop=stop)["error"] == host.STOPPED
    assert host.render("scene.py", str(tmp_path / "r"), stop=stop)["error"] == host.STOPPED
    assert host.RENDER.acquire(blocking=False)
    host.RENDER.release()


def test_a_program_started_by_the_drawing_gets_no_secret(monkeypatch, tmp_path):
    monkeypatch.setenv("FI_TEST_API_KEY", "sk-not-for-the-program")
    monkeypatch.setenv("FI_TEST_TOKEN", "t-not-for-the-program")
    out, late = host.child([sys.executable, "-c", "import os; print(sorted(k for k in os.environ if k in ('FI_TEST_API_KEY', 'FI_TEST_TOKEN')))"], 60, str(tmp_path))
    assert late is False and out.strip() == "[]", out
    assert "FI_TEST_API_KEY" not in host.env()


def test_the_scene_of_an_agent_is_drawn_by_fis_own_python(tmp_path):
    """``draw.py`` is copied into the folder of the agent and started by the agent's own ``python``. It must hand
    over to FI's Python: here the starting Python has no site packages at all, and the one it hands over to leaves a mark."""
    mark = tmp_path / "handed_over.txt"
    fi_python = _stand_in(tmp_path, "fipython", f"import runpy, sys\nopen(r'{mark}', 'w').write('yes')\nsys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name='__main__')\n")
    folder = tmp_path / "agent"
    folder.mkdir()
    text = (DRAWING / "draw.py").read_text(encoding="utf-8")
    text = text.replace('FI_ROOT = ""', f'FI_ROOT = {str(ROOT)!r}').replace('FI_PYTHON = ""', f'FI_PYTHON = {str(fi_python)!r}')
    (folder / "draw.py").write_text(text, encoding="utf-8")
    (folder / "scene.py").write_text(_scene("pass", "import os"), encoding="utf-8")  # refused before Blender is needed
    (folder / "STUDY.md").write_text("Anything.", encoding="utf-8")
    run = subprocess.run([sys.executable, "-S", "draw.py"], cwd=folder, capture_output=True, text=True, encoding="utf-8", timeout=180, stdin=subprocess.DEVNULL)
    assert run.returncode == 0, run.stderr[-2000:]
    assert mark.read_text() == "yes", run.stdout + run.stderr
    assert "no picture" in run.stdout and "must be repaired" in run.stdout and "no import" in run.stdout, run.stdout


# ------------------------------------------------------------------ the finer picture: curves, size, a computer without a graphics chip

def _smooth():
    """``core/drawing/smooth.py`` as the scene and the page load it: by itself, from its own folder."""
    spec = importlib.util.spec_from_file_location("fi_smooth", DRAWING / "smooth.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ring(n, r=10.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[r * np.cos(a), r * np.sin(a), 0 * a]


def test_a_sampled_circle_is_drawn_round_and_a_square_keeps_its_corners():
    smooth = _smooth()
    fine = smooth.smooth_line(_ring(24), True, .008, 0)
    middle = (fine + np.roll(fine, -1, 0)) / 2
    off = lambda p: float(np.abs(np.linalg.norm(p, axis=1) - 10).max())                     # noqa: E731
    assert off((_ring(24) + np.roll(_ring(24), -1, 0)) / 2) > .08, "as given, its pieces lie that far inside the circle"
    assert off(fine) < .01 and off(middle) < .02
    square = np.array([[0, 0], [9, 0], [9, 9], [0, 9], [0, 4]], float)
    assert np.array_equal(smooth.smooth_flat(square), square)


def _rendered(monkeypatch, tmp_path, device):
    """``host.render`` at the size of the final picture with a stand-in for Blender that says it ran on ``device``; the
    size of what is kept."""
    asked = []

    def child(argv, limit, cwd, stop=None):
        stem, dpi = argv[argv.index("--") + 2], int(argv[argv.index("--") + 3])
        asked.append((dpi, int(argv[argv.index("--") + 4]), limit))
        made = dpi if device != "CPU" else min(dpi, 300)                                      # as index.render does
        Image.new("RGBA", (made // 10, made // 10), "white").save(stem + ".png")
        Path(stem + ".json").write_text("{}")
        Path(stem + ".npz").write_bytes(b"")
        return f"SECONDS scene 0.1, record 0.1, finish 0.1, render 30.0 on {device}", False

    monkeypatch.setattr(host, "blender_status", lambda *a, **k: ((Path("blender"), "5.3.0"), ""))
    monkeypatch.setattr(host, "child", child)
    (tmp_path / "scene.py").write_text("")
    assert host.render(tmp_path / "scene.py", str(tmp_path / "r"), **host.FINAL, limit=host.FINAL_S)["error"] is None
    assert asked == [(600, 96, 240)]
    return Image.open(tmp_path / "r.png").size


@pytest.mark.parametrize("device", ["CUDA", "CPU"])
def test_the_kept_picture_has_the_size_of_its_page_with_and_without_a_graphics_chip(monkeypatch, tmp_path, device):
    assert host.PAGE_DPI == host.FINAL["dpi"] == 600
    assert _rendered(monkeypatch, tmp_path, device) == (60, 60)


# ------------------------------------------------------------------ the parts that need Blender

def _blender():
    found, why = find.blender_status()
    if found is None:
        pytest.skip(why)
    return found


def test_the_stored_scene_is_drawn_with_no_fault_and_the_same_things(tmp_path):
    _blender()
    stored = json.loads((FIXTURE / "cart_scene.json").read_text(encoding="utf-8"))
    run = host.run((FIXTURE / "cart_scene.txt").read_text(encoding="utf-8"), str(tmp_path / "drawn"), FACTS)
    assert run["drawn"], run["faults"]
    assert run["faults"] == []
    made = {g["name"]: g["count"] for g in run["rec"]["objects"]}
    assert made == {g["name"]: g["count"] for g in stored["objects"]} == {"cart": 1, "crate": 3}
    assert [a["way"] for a in run["rec"]["arrows"]] == ["right"]


def test_a_draft_is_held_against_the_build_note_too(tmp_path):
    """The one who draws learns at the first draft that a name of the study's own stands bare in the picture, and may quote the note."""
    _blender()
    text = (DRAWING / "draw.py").read_text(encoding="utf-8").replace('FI_ROOT = ""', f"FI_ROOT = {str(ROOT)!r}")
    scene = (FIXTURE / "cart_scene.txt").read_text(encoding="utf-8")
    quote = next(line for line in scene.splitlines() if line.startswith("WORDS"))
    said = quote.replace("A cart carries three crates", "A flat bed on wheels", 1)
    assert said != quote
    for name, content in (("draw.py", text), ("scene.py", scene.replace(quote, said)), ("STUDY.md", FACTS),
                          ("NOTE.md", f'## Names\n1. cart{words.COINED}flat bed on wheels". It is no machine. [text]\n2. cart: A flat bed on wheels. [field]\n')):
        (tmp_path / name).write_text(content, encoding="utf-8")
    run = subprocess.run([sys.executable, "draw.py"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=300, stdin=subprocess.DEVNULL)
    assert "'cart' is a name that only this study uses, no reader knows it. Say what it is instead: flat bed on wheels" in run.stdout, run.stdout + run.stderr
    assert "not in the text" not in run.stdout, run.stdout


def test_words_about_the_scale_are_refused_in_the_kept_picture_too(monkeypatch, tmp_path):
    """The draft said so; an agent that did not repair it had them in the paper, beside FI's own line on the scale."""
    from core import setup_schematic

    rec = json.loads((FIXTURE / "cart_scene.json").read_text(encoding="utf-8"))
    said = json.loads(json.dumps(rec))
    said["words"].append({**said["words"][0], "text": "drawn to scale", "raw": "drawn to scale"})
    bar = json.loads(json.dumps(said))
    bar["sizes"].append({"what": "scale bar", "text": "drawn to scale"})
    assert words.about_scale(rec) == [] == words.about_scale(bar)

    def page(scene, work, stem, *a, **k):
        Path(f"{stem}_scene.json").write_text(json.dumps(now), encoding="utf-8")
        return {"error": None, "faults": [], "caption": "A cart.", "words": {}}

    monkeypatch.setattr(host, "render", lambda *a, **k: {"error": None})
    monkeypatch.setattr(host, "page", page)
    monkeypatch.setattr(host, "check_words", lambda *a: [])
    text = (FIXTURE / "cart_scene.txt").read_text(encoding="utf-8")
    for now, faults in ((rec, 0), (said, 1)):
        must = setup_schematic.final(text, tmp_path / "round", FACTS, "")
        assert len(must) == faults and all("speaks about the scale" in q for q in must), must


def test_the_finish_of_the_render_changes_nothing_in_the_record(tmp_path):
    """The checks and the reader's lists read the record: it is written from the bodies as the scene gives them, before
    they are made finer, so it is the stored one, which was made without that step."""
    _blender()
    done = host.render(str(FIXTURE / "cart_scene.txt"), str(tmp_path / "r"), 60, 4)
    assert done["error"] is None and re.search(r"finish \d", done["line"]), done
    made = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    stored = json.loads((FIXTURE / "cart_scene.json").read_text(encoding="utf-8"))
    assert made["objects"] == stored["objects"]
    with np.load(tmp_path / "r.npz") as a, np.load(FIXTURE / "cart.npz") as b:
        assert all(np.array_equal(a[k], b[k]) for k in b.files)


def test_a_scene_that_shows_the_wrong_number_is_refused_after_the_render(tmp_path):
    _blender()
    text = (FIXTURE / "cart_scene.txt").read_text(encoding="utf-8").replace('"crate": 3', '"crate": 4')
    run = host.run(text, str(tmp_path / "drawn"), FACTS)
    assert any(f["refuses"] and "the text says 4 of crate, the drawing has 3" in f["text"] for f in run["faults"]), run["faults"]


# ------------------------------------------------------------------ finding Blender

def _always(*paths):
    return lambda: list(paths)


def test_none_found_says_why_in_one_plain_sentence(monkeypatch):
    monkeypatch.setattr(find, "candidates", _always())
    found, why = find.blender_status()
    assert found is None and find.find_blender() is None
    assert why == "Blender 5 or newer is not installed (looked on PATH and in the usual install folders)."


def test_a_blender_that_is_too_old_is_not_taken(monkeypatch, tmp_path):
    old = _stand_in(tmp_path, "old", "print('Blender 4.2.3 LTS')\n")
    monkeypatch.setattr(find, "candidates", _always(old))
    found, why = find.blender_status()
    assert found is None
    assert why.startswith("Blender 4.2.3 (") and "needs version 5 or newer" in why and "\n" not in why


def test_a_blender_of_version_five_is_found_and_the_newer_one_wins(monkeypatch, tmp_path):
    five = _stand_in(tmp_path, "five", "print('Blender 5.0.1')\n")
    newer = _stand_in(tmp_path, "newer", "print('Blender 5.3.0 (hash abc)')\n")
    monkeypatch.setattr(find, "candidates", _always(five, newer))
    assert find.find_blender() == (five, "5.0.1")  # the first one of the list that is good
    monkeypatch.setattr(find, "candidates", _always(_stand_in(tmp_path, "old2", "print('Blender 4.2.0')\n"), newer))
    assert find.find_blender() == (newer, "5.3.0")


def test_a_blender_that_hangs_is_stopped_and_counts_as_not_found(monkeypatch, tmp_path):
    beat = tmp_path / "beat.txt"
    hangs = _stand_in(tmp_path, "hangs", f"import time\nwhile True:\n    open(r'{beat}', 'w').write(str(time.time()))\n    time.sleep(0.2)\n")
    monkeypatch.setattr(find, "candidates", _always(hangs))
    started = time.monotonic()
    found, why = find.blender_status(limit=2)
    assert found is None and "did not say which Blender version it is within 2 s" in why
    assert time.monotonic() - started < 60
    assert beat.exists()
    time.sleep(1.5)
    before = beat.stat().st_mtime
    time.sleep(1.0)
    assert beat.stat().st_mtime == before, "the program that hung is still running"


def test_asking_blender_for_its_version_can_be_stopped(monkeypatch, tmp_path):
    """A study that is stopped while Blender is asked leaves nothing running and does not wait for the whole limit."""
    beat, stop = tmp_path / "beat.txt", threading.Event()
    hangs = _stand_in(tmp_path, "hangs", f"import time\nwhile True:\n    open(r'{beat}', 'w').write(str(time.time()))\n    time.sleep(0.2)\n")
    monkeypatch.setattr(find, "candidates", _always(hangs))

    def when_it_runs():
        while not beat.exists():
            time.sleep(0.05)
        stop.set()

    threading.Thread(target=when_it_runs, daemon=True).start()
    began = time.monotonic()
    assert find.blender_status(limit=100, stop=stop)[0] is None and time.monotonic() - began < 60
    time.sleep(1)
    before = beat.stat().st_mtime
    time.sleep(1)
    assert beat.stat().st_mtime == before


def test_a_blender_that_cannot_be_started_is_not_found_and_nothing_is_raised(monkeypatch, tmp_path):
    broken = tmp_path / ("blender.exe" if os.name == "nt" else "blender")
    broken.write_text("this is not a program", encoding="utf-8")
    monkeypatch.setattr(find, "candidates", _always(broken))
    assert find.version_of(broken) is None
    assert find.find_blender() is None


def test_blender_is_asked_for_its_version_without_any_secret_of_fis(monkeypatch, tmp_path):
    seen = tmp_path / "environment.txt"
    spy = _stand_in(tmp_path, "spy", f"import os\nopen(r'{seen}', 'w').write(repr(sorted(os.environ)))\nprint('Blender 5.1.0')\n")
    monkeypatch.setenv("FI_TEST_API_KEY", "sk-not-for-blender")
    monkeypatch.setenv("FI_TEST_SECRET", "s-not-for-blender")
    monkeypatch.setenv("FI_TEST_PLAIN", "fine")
    monkeypatch.setattr(find, "candidates", _always(spy))
    assert find.find_blender() == (spy, "5.1.0")
    passed = seen.read_text(encoding="utf-8")
    assert "FI_TEST_PLAIN" in passed and "FI_TEST_API_KEY" not in passed and "FI_TEST_SECRET" not in passed


def test_the_folders_of_the_usual_installs_are_tried_newest_first():
    listed = find._newest_first(["/x/Blender 4.2/blender", "/x/Blender 10.0/blender", "/x/Blender 5.3/blender"])
    assert [p.parent.name for p in listed] == ["Blender 10.0", "Blender 5.3", "Blender 4.2"]


def test_blender_on_the_path_is_tried_first(monkeypatch, tmp_path):
    on_path = _stand_in(tmp_path, "blender", "print('Blender 5.2.0')\n")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert find.candidates()[0].resolve() == on_path.resolve()
