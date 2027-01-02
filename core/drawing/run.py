"""Runs inside Blender: builds the scene of one figure, writes its record and renders it.

Arguments after ``--``: scene file, stem of the output files, dpi, samples, ``auto`` or ``cpu``, threads. Any error is written
to ``<stem>.faults.json``; the exit code of the program says nothing."""
import json
import os
import sys
import time
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import finish
import index
import kit
from safe import load, said
path, stem, dpi, spp, device, threads = sys.argv[sys.argv.index("--") + 1:]
stage = "scene"
try:
    m = load(path)
    t = [time.time()]
    kit.start(m.V)
    m.scene(kit)
    t.append(time.time())
    index.record(stem)
    t.append(time.time())
    finish.finish()
    t.append(time.time())
    stage = "render"
    kind = index.render(stem + ".png", int(dpi), int(spp), threads=int(threads), device=device)
    t.append(time.time())
    print("SECONDS scene %.1f, record %.1f, finish %.1f, render %.1f on %s" % (*[b - a for a, b in zip(t, t[1:])], kind))
except BaseException as e:
    json.dump(dict(stage=stage, error=said(e)), open(stem + ".faults.json", "w", encoding="utf-8"), ensure_ascii=False)
    import traceback
    traceback.print_exc()
