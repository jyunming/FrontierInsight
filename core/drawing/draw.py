"""python draw.py      Draws scene.py of this folder: draft.png, and prints what the checks found.  About 10 seconds.

FI copies this file into the folder of the agent that draws and fills in the two values below: the folder that holds
FI's ``core`` package, and FI's own Python. The ``python`` on the agent's path need not have matplotlib or numpy: this
file starts nothing but FI's Python. Run in place, it uses the checkout it lies in and the Python that started it."""
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
FI_ROOT = ""        # set by FI when it copies this file
FI_PYTHON = ""      # set by FI when it copies this file
H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
ROOT = FI_ROOT or os.path.abspath(H + "/../..")
PYTHON = FI_PYTHON or sys.executable

if os.path.normcase(os.path.abspath(PYTHON)) != os.path.normcase(os.path.abspath(sys.executable)) and not os.environ.get("FI_DRAW_INNER"):
    done = subprocess.run([PYTHON, os.path.abspath(__file__), *sys.argv[1:]], env={**os.environ, "FI_DRAW_INNER": "1"}, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", creationflags=0x08000000 if os.name == "nt" else 0)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(done.stdout, end="")
    sys.exit(done.returncode)

import shutil

sys.path.insert(0, ROOT)
from core.drawing import host

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
t = time.time()
n = 1 + len([q for q in os.listdir(H + "/drafts")]) if os.path.isdir(H + "/drafts") else 1
d = f"{H}/drafts/{n}"
note = open(H + "/NOTE.md", encoding="utf-8").read() if os.path.exists(H + "/NOTE.md") else ""
R = host.run(open(H + "/scene.py", encoding="utf-8").read(), d, open(H + "/STUDY.md", encoding="utf-8").read(), note=note)
if os.path.exists(d + "/draft.png"):
    shutil.copy(d + "/draft.png", H + "/draft.png")
print(f"draft {n}:", "draft.png is ready, look at it" if R["drawn"] else "no picture", f"({time.time() - t:.0f} s)")
for f in R["faults"]:
    print("- must be repaired:" if f["refuses"] else "- could be better:", f["text"])
if not R["faults"]:
    print("- the checks found nothing")
