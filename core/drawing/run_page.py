"""The page half of a drawing: puts the words on the picture, runs the library's own checks and writes the record.

Arguments: scene file, stem of the render, stem of the figure, dpi, ``1`` to write a PDF as well. Any error is written to
``<stem>.faults.json``."""
import json
import os
import sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
for q in (sys.stdout, sys.stderr):
    q.reconfigure(encoding="utf-8", errors="replace")
from safe import load, said
path, work, stem, dpi, pdf = sys.argv[1:]
out = dict(error=None, faults=[], says=None, words=None, caption="")
try:
    from page import Page
    from check import check, taste
    m = load(path)
    p = Page(m.V, work)
    m.page(p)
    cap = getattr(m, "CAPTION", "")
    p.save(stem, cap if isinstance(cap, str) else "", int(dpi), pdf == "1")
    says = getattr(m, "SAYS", None)
    out["says"], out["words"], out["caption"] = says, getattr(m, "WORDS", None), cap
    out["faults"] = [dict(text=b, refuses=not taste(b)) for b in check(stem + "_scene.json", says)]
except BaseException as e:
    out["error"] = said(e)
    import traceback
    traceback.print_exc()
json.dump(out, open(stem + ".faults.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
