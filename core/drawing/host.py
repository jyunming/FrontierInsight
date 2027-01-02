"""Runs one scene file through everything FI checks before a drawing may be shown.

The steps: the closed form of the text, a render in Blender, the page (words, arrows, sizes), the library's own checks on the
record, then the checks of the words against the study. One render runs at a time, each program has a time limit and no
console window, and none gets a secret of FI's environment. ``run`` gives back every fault, each marked as refusing or not."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import psutil
from PIL import Image

from core.execution import scrub_secrets
from core.proc_tree import ProcessTree
from core.study_runs import being_timed

from . import record
from .closed import MUST, closed_form, picture_part
from .find import blender_status
from .words import about_scale, check_caption, check_words, coined, sketches, with_note

HERE = os.path.dirname(os.path.abspath(__file__))
DRAFT_S, FINAL_S, PAGE_S, THREADS = 180, 240, 60, 3      # seconds; the first render after an update of Blender or of this library takes some 80 s more, once
FINAL = dict(dpi=600, samples=96)   # the picture that is kept; its page is saved at PAGE_DPI, so that no point of the render is lost
PAGE_DPI = 600
RENDER = threading.Lock()
STOPPED = "the study no longer waits for the picture"


def env():
    """The environment of a program started here: no secret, and the numerical libraries held to ``THREADS`` threads."""
    return scrub_secrets() | {"OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "3", "MKL_NUM_THREADS": "3", "PYTHONDONTWRITEBYTECODE": "1"}


def whole(pid):
    """A program and what it started, as far as they are still there."""
    try:
        first = psutil.Process(pid)
        return [first, *first.children(recursive=True)]
    except psutil.Error:
        return []


def each(programs, what):
    """Suspends or resumes them."""
    for p in programs:
        try:
            getattr(p, what)()
        except (psutil.Error, OSError):                 # ended meanwhile
            pass


#: Run by a Python of its own, which then becomes the program: on Linux the system ends the program (also one that stands still)
#: when the one who started it is gone (the thread of :func:`child`, which waits for it). Its first argument is that one: when it
#: is gone already, nothing starts.
_ENDS_WITH_ME = ("import ctypes, os, signal, sys\n"
                 "ctypes.CDLL(None).prctl(1, signal.SIGKILL)\n"          # PR_SET_PDEATHSIG, which a program keeps when it becomes another
                 "if os.getppid() == int(sys.argv[1]): os.execvp(sys.argv[2], sys.argv[2:])\n")


def ends_with_me(argv):
    """The command that runs ``argv`` so that it does not outlive this process. A tree of its own (``ProcessTree``) is not reached
    when the agent that draws is stopped with all it started, and this process can then not resume or stop it. Windows does this
    by itself: the tree's job ends with this process, and lies in the agent's."""
    return [sys.executable, "-I", "-S", "-c", _ENDS_WITH_ME, str(os.getpid()), *argv] if sys.platform.startswith("linux") else argv


def until_quiet(stop):
    """Waits while FI runs a study's code that it times (a render beside it would make it slower): the seconds it took."""
    t = time.monotonic()
    while being_timed() and not (stop is not None and stop.is_set()):
        time.sleep(.5)
    return time.monotonic() - t


def child(argv, limit, cwd, stop=None):
    """Runs a program for at most ``limit`` seconds: ``(its output, stopped for taking too long?)``. It stands still while FI times a
    study's code (that time does not count); a lower priority is no help: beside a run on every core it then gets no core at all
    and misses its limit. Its whole process tree is stopped at the limit, and as soon as the event ``stop`` is set (who started the
    drawing from another thread cannot end it otherwise)."""
    until_quiet(stop)
    if stop is not None and stop.is_set():
        return "", True
    with ProcessTree(ends_with_me(argv), cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", env=env()) as tree:
        end = time.monotonic() + limit
        while True:
            try:
                return tree.proc.communicate(timeout=max(.01, min(end - time.monotonic(), .5)))[0], False
            except subprocess.TimeoutExpired:
                if time.monotonic() >= end or (stop is not None and stop.is_set()):
                    tree.kill()
                    return tree.proc.communicate()[0], True
            if being_timed():
                still = whole(tree.pid)
                each(still, "suspend")
                end += until_quiet(stop)
                each(still, "resume")


def one_render(stop):
    """Waits until no other render runs; False when ``stop`` was set meanwhile."""
    while not RENDER.acquire(timeout=.5):
        if stop is not None and stop.is_set():
            return False
    if stop is not None and stop.is_set():
        RENDER.release()
        return False
    return True


def render(scene, out, dpi=150, samples=16, limit=DRAFT_S, device="auto", stop=None):
    """Renders scene (a path) to out.png, out.json, out.npz.  dict(error, seconds, waited, line)"""
    t0 = time.time()
    blender, why = blender_status(stop=stop)
    if blender is None:
        return dict(error=why, seconds=0.0, waited=0.0, line="")
    if not one_render(stop):
        return dict(error=STOPPED, seconds=0.0, waited=round(time.time() - t0, 1), line="")
    try:
        t = time.time()
        with tempfile.TemporaryDirectory(prefix="fi3d_", ignore_cleanup_errors=True) as d:
            shutil.copy(scene, d + "/scene.py")
            o, late = child([str(blender[0]), "-b", "-t", str(THREADS), "--factory-startup", "--offline-mode", "--python-exit-code", "3", "-P", HERE + "/run.py", "--", d + "/scene.py", d + "/r", str(dpi), str(samples), device,
                             str(THREADS)], limit, d, stop)
            err = f"the picture was not ready after {limit} s: fewer or simpler parts" if late else None
            if not late and os.path.exists(d + "/r.faults.json"):
                err = json.load(open(d + "/r.faults.json", encoding="utf-8"))["error"]
            elif not late and not all(os.path.exists(d + "/r" + q) for q in (".png", ".json", ".npz")):
                err = "Blender stopped: " + o[-300:]
            if not err:
                for q in (".png", ".json", ".npz"):
                    shutil.copy(d + "/r" + q, out + q)
        line = re.search(r"SECONDS.*", o)
        if not err and dpi > 300 and line and line[0].rstrip().endswith("on CPU"):         # index.render drew it at 300 dpi: enlarged smoothly, so that the page shows no squares
            with Image.open(out + ".png") as file:
                im = file.copy()
            im.resize((round(im.width * dpi / 300), round(im.height * dpi / 300)), Image.LANCZOS).save(out + ".png")
        return dict(error=err, seconds=round(time.time() - t, 1), waited=round(t - t0, 1), line=line[0] if line else o[-800:] if err else "")
    finally:
        RENDER.release()


def page(scene, work, stem, dpi=150, pdf=False, stop=None):
    """The page half, in FI's own Python: words, arrows and sizes on the render, the library's checks, the record."""
    o, late = child([sys.executable, HERE + "/run_page.py", scene, work, stem, str(dpi), "1" if pdf else "0"], PAGE_S, HERE, stop)
    if late or not os.path.exists(stem + ".faults.json"):
        return dict(error="the page was not ready in time" if late else o[-400:], faults=[])
    return json.load(open(stem + ".faults.json", encoding="utf-8"))


def run(text, folder, facts, last=None, use_words=True, note=""):
    """One written file through all the code, held against the text of the study and its build note: dict(text, faults=[dict(text, refuses, by)], drawn, scene, work, stem, render)."""
    os.makedirs(folder, exist_ok=True)
    scene = folder + "/scene.py"
    open(scene, "w", encoding="utf-8", newline="\n").write(text)
    R = dict(text=text, scene=scene, folder=folder, faults=[], drawn=False, render=None, work=None, stem=folder + "/draft", rec=None, words=None)
    add = lambda by, L: R["faults"].extend(dict(text=q, refuses=True, by=by) for q in L)
    add("closed form", closed_form(text, MUST if use_words else [q for q in MUST if q != "WORDS"]))
    if not R["faults"]:
        if last and last["work"] and picture_part(last["text"]) == picture_part(text):
            R["work"], R["render"] = last["work"], dict(error=None, seconds=0, reused=True)
        else:
            R["render"] = render(scene, folder + "/r")
            R["work"] = None if R["render"]["error"] else folder + "/r"
            if R["render"]["error"]:
                add("Blender", ["The scene stopped with an error: " + R["render"]["error"]])
        if R["work"]:
            if os.path.exists(R["stem"] + ".faults.json"):
                os.remove(R["stem"] + ".faults.json")
            P = page(scene, R["work"], R["stem"])
            if P["error"]:
                add("page", ["The page stopped with an error: " + P["error"]])
            else:
                R["drawn"], R["rec"], R["words"] = True, json.load(open(R["stem"] + "_scene.json", encoding="utf-8")), P["words"]
                R["faults"] += [dict(f, by="library check") for f in P["faults"]]
                add("caption", check_caption(P["caption"]))
                add("FI's own line", about_scale(R["rec"]))
                add("counts", record.counts(R["rec"], facts, R["words"] or {}))
                add("names", coined(R["rec"], note) + sketches(R["rec"]))
                if use_words:
                    add("words", check_words(R["rec"], P["words"], facts + with_note(note)))
    json.dump(dict(faults=R["faults"], render=R["render"], drawn=R["drawn"]), open(folder + "/faults.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return R
