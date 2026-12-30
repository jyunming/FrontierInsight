"""The figures a study is asked for whose values its own code wrote to its files, drawn by FI.

A commission may ask for several results against a setting; the study's code computes them all at every setting, writes them to
one file of hundreds of rows, and draws one of them. The others are too many for a table and were in no figure. The call that
picks the missing tables (core/file_tables.py) also names such figures: which file, which column runs along the axis, which one
tells the lines apart, which results get a panel each. It gives choices only; FI checks them against the file
(:func:`build`), draws the points themselves (:func:`draw`) and says in the caption which rows are drawn.

* One point for each line and place on the axis: two rows there mean that runs were mixed, and the figure is refused; so is a
  setting of the plan that still takes several values and is not on the figure.
* A cell with no number is a gap in its line, counted in the caption; nothing is worked out in between.
* The drawing runs in a process of its own (``python -m core.file_figures``) with FI's figure style, so the figure gets the
  same record, paper copy and caption as one the study's code draws.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

STEM = "from_the_files_"
MAX_FIGURES, MAX_PANELS, MAX_LINES, MIN_PLACES = 2, 6, 8, 5
#: A result that is positive everywhere and spans more than this factor is drawn on a log axis.
_LOG_FROM = 1000.0
TIMEOUT_S = 180


def _heading(choice: Any, protocol: dict[str, Any], known: set[str], columns: list[str]) -> tuple[str, str]:
    """``(the axis label of a column, "")`` in the plan's words when it is one of its results, else in the answer's; or
    ``("", what is wrong)``."""
    from . import file_tables as _files

    column = str(choice.get("column") or "") if isinstance(choice, dict) else ""
    if column not in columns:
        return "", f"there is no column {column!r}"
    label, unit = _files._titles(protocol).get(column, ("", ""))
    name = label or " ".join(str(choice.get("name") or "").split())
    if not name or len(name) > 90 or name in columns and "_" in name:
        return "", f"the `name` of {column} must say in words what it holds"
    if not label and (typed := [n for n in _files._DIGITS.findall(name) if n not in known]):
        return "", f"the `name` of {column} types a number ({', '.join(typed)}): say it without one"
    return _files.heading(name, unit or _files._unit(column, str(choice.get("unit") or ""))), ""


def build(choice: dict[str, Any], found: list[Any], protocol: dict[str, Any], words: str) -> tuple[dict[str, Any], str]:
    """``(what to draw, "")``, or ``({}, what is wrong with the choice)``. ``words``: the commission's text, whose numbers a
    name may repeat."""
    from . import file_tables as _files

    sheet = _files.named(found, choice.get("sheet"))
    if sheet is None:
        return {}, f"there is no sheet {choice.get('sheet')!r}"
    rows, where, why = _files.kept_rows(sheet, choice.get("where"))
    if why:
        return {}, why
    along = choice.get("along") if isinstance(choice.get("along"), dict) else {}
    lines = choice.get("lines") if isinstance(choice.get("lines"), dict) else {}
    results = [r for r in choice.get("results") or [] if isinstance(r, dict)] if isinstance(choice.get("results"), list) else []
    x, by, ids = str(along.get("column") or ""), str(lines.get("column") or ""), [str(r.get("column") or "") for r in results]
    if not 1 <= len(ids) <= MAX_PANELS or len({x, by, *ids}) != len(ids) + 2:
        return {}, f"`results` must name one to {MAX_PANELS} columns, each once, and none of them is the axis or tells the lines apart"
    known = set(re.findall(r"\d+(?:\.\d+)?", " ".join([words, *(str(v) for v in where.values()), *sheet.columns])))
    heads = []
    for c in (along, *results):
        head, why = _heading(c, protocol, known, sheet.columns)
        if why:
            return {}, why
        heads.append(head)
    if by and by not in sheet.columns:
        return {}, f"there is no column {by!r}"
    if [1 for r in rows if _files._number(r.get(x)) is None]:
        return {}, f"{x} is no column of numbers, so nothing can be drawn against it"
    loose = [c for c in sheet.columns if c in _files._settings(protocol) and c not in (x, by) and c not in ids
             and len({_files._text(r.get(c)) for r in rows}) > 1]
    if loose:
        return {}, f"the rows are at several values of {', '.join(loose)}, which the figure does not show: keep one with `where`"
    points: dict[str, dict[float, dict[str, Any]]] = {}
    for r in rows:
        line = points.setdefault(_files._text(r.get(by)) if by else "", {})
        at = _files._number(r.get(x))
        if at in line:
            return {}, (f"two rows stand at the same {x}{f' and {by}' if by else ''}: they come from different runs or settings. "
                        "Keep one kind with `where`")
        line[at] = r
    if len(points) > MAX_LINES:
        return {}, (f"it has {len(points)} lines, more than the {MAX_LINES} a panel takes: make two "
                    f"figures, each with the lines that belong together, by `where` on {by}")
    places = {at for line in points.values() for at in line}
    if len(places) < MIN_PLACES:
        return {}, f"{x} takes {len(places)} values only: make a table of it"
    said = lines.get("words") if isinstance(lines.get("words"), dict) else {}
    said = {str(k): " ".join(str(v).split()) for k, v in said.items() if str(v).strip()}
    names = {v: said.get(v) or (v[:-2] if re.fullmatch(r"-?\d+\.0", v) else v) for v in points}
    if len(set(names.values())) != len(names) or [n for v in said.values() for n in _files._DIGITS.findall(v) if n not in known]:
        return {}, f"`words` of {by} must give each of its values a name of its own, with no number the study does not name"
    if by and by.lower() not in _files._EMPTY and all(_files._number(v) is not None for v in names.values()):
        head, why = _heading(lines, protocol, known, sheet.columns)
        if why:
            return {}, why
        names = {v: f"{head}: {n}" for v, n in names.items()}
    panels, gaps, asked = [], 0, 0
    for column, head in zip(ids, heads[1:]):
        drawn = {names[v]: [sorted(line), [_files._number(line[at].get(column)) for at in sorted(line)]] for v, line in points.items()}
        values = [y for _xs, ys in drawn.values() for y in ys if y is not None]
        if len(values) * 2 < len(rows):
            return {}, f"{column} holds a number in {len(values)} of {len(rows)} rows only"
        gaps, asked = gaps + len(rows) - len(values), asked + len(rows)
        panels.append({"ylabel": head, "log": min(values) > 0 and max(values) / min(values) > _LOG_FROM, "lines": drawn})
    note = "Drawn from the file the study's analysis wrote."
    if held := [c for c in where if c not in (x, by)]:
        note += f" Only the rows with {_files.held_said(rows, held, protocol)}."
    if x in where and len(places) < len({_files._text(r.get(x)) for r in sheet.rows}):
        note += f" The file also holds other values of {heads[0]}."
    if by in where and len(points) < len({_files._text(r.get(by)) for r in sheet.rows}):
        note += " The file also holds other lines."
    if gaps:
        note += f" The file gives no number for {gaps} of the {asked} points; they are gaps."
    return {"xlabel": heads[0], "panels": panels, "note": note}, ""


def made(answer: dict[str, Any], found: list[Any], protocol: dict[str, Any], words: str) -> tuple[list[dict[str, Any]], list[str]]:
    """``(what to draw, figure by figure; what is wrong with the others)`` of an answer."""
    out: list[dict[str, Any]] = []
    wrong: list[str] = []
    for n, choice in enumerate(answer.get("figures") or [], 1):
        spec, why = build(choice, found, protocol, words) if len(out) < MAX_FIGURES else ({}, f"more than {MAX_FIGURES} figures")
        if spec in out:
            spec, why = {}, "it is the same as another one"
        if spec:
            out.append(spec)
        else:
            what = " ".join(str(choice.get("answers") or "").split())[:200]
            wrong.append(f"figure {n}{f' ({what})' if what else ''}: {why}")
    return out, wrong


async def draw(quest_root: Path, fi_dir: Path, specs: list[dict[str, Any]], paper_style: str) -> tuple[list[str], str]:
    """Draw every one of ``specs`` as ``figures/from_the_files_<n>.png``: ``(the files' names, "")``, or what went wrong with
    the files that are there. Each figure's record says from which rows it is (``note``)."""
    return await draw_named(quest_root, fi_dir, {f"{STEM}{n}.png": spec for n, spec in enumerate(specs, 1)}, paper_style)


async def draw_search(quest_root: Path, fi_dir: Path, protocol: dict[str, Any], paper_style: str) -> tuple[list[str], str]:
    """Draw how the search for the best design went, from FI's record of it, as ``figures/search_progress.png``
    (:func:`core.analysis_figures.progress_spec`), for a study whose analysis FI did not write: ``(the file's name, "")``, or why
    there is none. A file of that name the study's code saved is replaced, or removed when FI cannot draw it: the figure is
    listed as the search's progress, and the record says what the search did."""
    from . import analysis_figures as _figs
    from . import file_tables as _files

    from .plot_style import RECORDS_DIRNAME

    stem = Path(_figs.PROGRESS_FILE).stem
    for folder in (Path(quest_root) / "figures", Path(quest_root) / "figures" / "paper", Path(fi_dir) / RECORDS_DIRNAME):
        for old in folder.glob(f"{stem}.*"):
            old.unlink(missing_ok=True)
    data = await asyncio.to_thread(_figs._read_record, str(Path(quest_root).resolve()))
    words = _files._titles(protocol).get(str(data["objective"].get("quantity") or ""), ("", ""))
    spec, _status, why = _figs.progress_spec(data, words if words[0] else None)
    if not spec:
        return [], why
    return await draw_named(quest_root, fi_dir, {_figs.PROGRESS_FILE: {"search": spec, "note": (
        "Drawn by FI from its record of every evaluation. " + spec["note"]).strip()}}, paper_style)


async def draw_named(quest_root: Path, fi_dir: Path, wanted: dict[str, dict[str, Any]], paper_style: str) -> tuple[list[str], str]:
    """Draw ``{file name: what to draw}`` in a process of its own with FI's figure style (:func:`draw`)."""
    from .execution import scrub_secrets
    from .plot_style import RECORDS_DIRNAME, write_boot

    quest_root, fi_dir = Path(quest_root).resolve(), Path(fi_dir).resolve()
    names, specs = list(wanted), list(wanted.values())
    records = fi_dir / RECORDS_DIRNAME
    records.mkdir(parents=True, exist_ok=True)
    for name in names:  # what is there after the drawing is this drawing's
        for old in (quest_root / "figures" / name, records / f"{Path(name).stem}.json"):
            old.unlink(missing_ok=True)
    path = [str(write_boot(fi_dir, paper_style)), str(Path(__file__).resolve().parent.parent), os.environ.get("PYTHONPATH", "")]
    env = {**scrub_secrets(), "FI_FIGURE_RECORDS": str(records), "MPLBACKEND": "Agg", "PYTHONPATH": os.pathsep.join(p for p in path if p)}
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-B", "-m", "core.file_figures", cwd=str(quest_root), env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
    try:
        said, _ = await asyncio.wait_for(proc.communicate(json.dumps(dict(zip(names, specs))).encode("utf-8")), TIMEOUT_S)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        said = b"it took too long"
    done = []
    for name, spec in zip(names, specs):
        record = records / f"{Path(name).stem}.json"
        try:  # a figure with no record has no caption that says what it shows, so it is not used
            data = json.loads(record.read_text(encoding="utf-8"))
            data["note"] = spec["note"]
            record.write_text(json.dumps(data), encoding="utf-8")
        except (OSError, ValueError, TypeError):
            continue
        if (quest_root / "figures" / name).is_file():
            done.append(name)
    return done, "" if len(done) == len(names) else " ".join(said.decode("utf-8", "replace").split())[-300:] or "no file was saved"


def _figure(plt: Any, name: str, spec: dict[str, Any]) -> None:
    """Draw and save one figure."""
    import textwrap

    from matplotlib.ticker import NullFormatter

    panels = spec["panels"]
    wide = 2 if len(panels) == 4 else min(len(panels), 3)
    high = -(-len(panels) // wide)
    fig, axes = plt.subplots(high, wide, figsize=(1.5 + 3.2 * wide, 2.9 * high + 1.0), sharex=True, squeeze=False, layout="constrained")
    flat = list(axes.flat)
    several = len(panels[0]["lines"]) > 1
    for ax, panel in zip(flat, panels):
        for label, (xs, ys) in panel["lines"].items():
            ax.plot(xs, [float("nan") if y is None else y for y in ys], label=label or None, linewidth=1.4,
                    **({"marker": "o", "markersize": 3} if len(xs) <= 25 else {}))
        ax.set_ylabel(textwrap.fill(panel["ylabel"], 22))
        if panel["log"]:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
    for k, ax in enumerate(flat):
        if k >= len(panels):
            ax.set_visible(False)
        elif k + wide >= len(panels):  # the lowest panel of its column
            ax.tick_params(labelbottom=True)
    fig.supxlabel(spec["xlabel"], fontsize=plt.rcParams["axes.labelsize"])
    if several:
        handles, labels = flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=min(len(labels), 5), frameon=False)
    fig.savefig(Path("figures") / name, dpi=200)


def _main() -> None:
    """Draw the figures given on stdin (``{file name: what to draw}``) into ``figures/``."""
    import matplotlib.pyplot as plt

    from . import analysis_figures as _figs

    Path("figures").mkdir(exist_ok=True)
    failed = 0
    for name, spec in json.loads(sys.stdin.buffer.read().decode("utf-8")).items():
        try:
            if "search" in spec:
                _figs.draw_progress(spec["search"], str(Path("figures") / name))
            else:
                _figure(plt, name, spec)
        except Exception as e:  # noqa: BLE001 -- the other figure is still drawn
            failed = 1
            print(f"{name}: {type(e).__name__}: {e}")
        plt.close("all")
    sys.exit(failed)


if __name__ == "__main__":
    _main()
