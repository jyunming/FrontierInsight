"""The picture of the thing a study is about: the study's own coding agent draws it, FI checks it, and the paper shows it in
place of the chart of the set-up (``core/setup_flow.py``) only when nothing in it disagrees with the study's text. Made only
when the config asks for it (``output.system_schematic: true``).

How it goes (:func:`draw`), at most :data:`ROUNDS` rounds:

1. Before the first round a model writes the build note (``core/setup_schematic_note.py``): how the things are built and which way
   things go at the numbers of the study.
2. The agent gets the text of the study (``core/setup_schematic_facts.py``), the note, the guide of FI's drawing library
   (``core/drawing``) and a small program that draws a draft, in a folder of its own outside the study. It writes one file,
   ``scene.py``.
3. FI draws the final picture from that file with its own copy of the library (:func:`final`), and has it read
   (``core/setup_schematic_read.py``): its own checks, then a few questions to a model.
4. What does not agree goes back to the agent, in the same conversation. An answer that could not be used is no fault of the
   picture: it never goes back, the picture is read once more. After the last round a picture that is still refused is read
   once more too: accepted then, it is shown; refused again, the chart of the set-up stays.

A text that names nothing with a shape or a place gets no picture (the agent says so in the file ``NO_OBJECT``).

Everything is written in ``.fi/setup_schematic.json`` as it happens, each call before it is made, and each round has its folder
in ``.fi/setup_schematic/``: a study that stopped goes on where it was, with the rounds it has left. A finished outcome, a
failure too, is kept by a digest of the texts, the prompts and FI's drawing code, so an analysis that runs again makes no call
when none of them changed. An outcome that says nothing about the picture (``retry``: no Blender, a used-up limit, not ready in
time) is taken up again at the next analysis.

Nothing here stops a study: :func:`draw_quietly` and :func:`place_quietly` raise nothing but the cancelling of their own task,
and every outcome without a picture leaves the chart of the set-up and one plain line in ``QUALITY.md`` (:func:`quality_line`)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import string
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import setup_flow as _flow
from . import setup_schematic_list as _list
from . import setup_schematic_note as _note
from . import setup_schematic_read as _read
from .agent_coder import ClaudeCliRunner, RunnerOutput
from .drawing import host as _host
from .drawing import record as _seen
from .drawing.words import about_scale, base, coined, copies, drawn_only, numbers, sketches, with_note
from .setup_schematic_facts import facts_text

FILE = "setup_schematic.png"
RECORD = "setup_schematic.json"
#: The folder of the rounds in ``.fi/``.
WORK = "setup_schematic"
SCHEMA = 2
#: The steps of the provider settings: who draws, and who reads the picture.
NODE = "setup_schematic"
READ_NODE = "setup_schematic.read"
#: The prompts of the agent: the task, and what goes back to it.
TASK, AGAIN = "setup_schematic", "setup_schematic_again"
#: What the reading would only like better is never a reason to send a picture back; it is told when the picture goes back anyway.
WISHES = "These points are no faults. Do them where it is easy and the picture stays clear:"
#: The rounds of the agent (the first, and two returns), and the seconds one of them may take.
ROUNDS, ROUND_S = 3, 720
#: The most model calls one picture may cost, however often the study was stopped and resumed: the rounds, and the note and each
#: question of each reading (one more than there are rounds) asked twice.
MAX_CALLS = ROUNDS + 2 + (ROUNDS + 1) * 2 * len(_read.QUESTIONS)
DRAWING = Path(_host.HERE)

# ------------------------------------------------------------------------------------------- what a person is told, and why

CHART = "Figure 1 is a chart of the set-up"
NO_BLENDER = ("{found} For a picture of the thing studied, install Blender 5 or newer (free, about 1 GB, blender.org); FI then "
              "uses it by itself")
OTHER_MODEL = ("a picture of the thing studied is drawn by the `claude` command-line tool, and this study's model is another one. "
               "To have `claude` draw it, name `claude_cli` for the step `setup_schematic` under `provider.node_providers`")
NO_CLAUDE = ("a picture of the thing studied is drawn by the `claude` command-line tool, which is not installed on this "
             "computer")
NO_OBJECT = "the text of the study names nothing that has a shape or a place, so there is nothing to draw"
NOT_PASSED = "a picture of the thing studied was made, but it did not agree with the text of the study, so it is not shown"
NOT_DRAWN = "the program that draws the picture of the thing studied ended without one"
LIMIT = "the model's usage limit was reached, or its sign-in was refused, while the picture of the thing studied was made"
NOT_READ = "the model that compares the picture of the thing studied with the text gave no answer that could be used"
NO_NOTE = "the drawing needs a description of how the thing studied is built, and the model gave none that could be used"
NO_PICTURES = "the model that compares the picture of the thing studied with the text cannot read pictures"
LATE = "the picture of the thing studied was not ready in time"
FAULT = "FI could not make the picture of the thing studied ({error})"
IN_DOCKER = "a study that runs in Docker gets no picture of the thing studied"
TWO_COLUMNS = "a two-column paper leaves too little room for a picture of the thing studied"
ONE_STEP = "no picture of the thing studied is made for a study that is run one step at a time"
EARLIER_PLAN = "the picture of the thing studied was made for an earlier version of the study's plan"
FILE_GONE = "the file of the picture of the thing studied is missing or was changed"
NO_CHART = "the plan says too little about the set-up"
OWN_FILE = f"the run drew a figure of its own named {FILE}"


class Runner(ClaudeCliRunner):
    """The Claude command-line tool as the one who draws, on this computer. The id of its conversation is kept when a round
    is stopped on time (``asked``), so the next round can go on with it. It may write only its scene file (or the reason why
    there is nothing to draw) and run only FI's drawing program. Every other command is refused, and so is a change to any other
    file, FI's own in its folder included; it reads only its folder."""

    asked = ""
    host_mode = "default"
    host_allows = ("Bash(python draw.py)", "Bash(python3 draw.py)", "Edit(scene.py)", "Edit(NO_OBJECT)")

    def claude_args(self, *, session_id: str, resume: bool) -> list[str]:
        self.asked = session_id
        return super().claude_args(session_id=session_id, resume=resume)


def drawer(config: Any, agent_mode: bool) -> Runner | None:
    """Who draws: the Claude command-line tool when the person's settings name it, for the step ``setup_schematic`` or else for
    the code-writing step (or when it writes this study's code anyway); ``None`` for every other one, none of which was
    tried. An installed ``claude`` alone is not enough: the drawing is paid by that account, which is the person's to choose.
    The model and the reasoning level are those of the settings."""
    from .agent_runners import RUNNERS, step_provider
    from .provider import model_for_node, node_provider_for

    provider = config.provider
    own = node_provider_for(getattr(provider, "node_providers", None), NODE)
    step = own or node_provider_for(getattr(provider, "node_providers", None), "implement")
    name, effort = step_provider(config)
    if own is not None:
        name, effort = str(own[1].name or ""), str(getattr(own[1], "reasoning_effort", "") or "")
    if name != "claude_cli":
        return Runner(mode="host", effort="high") if agent_mode and own is None and name not in RUNNERS else None
    models = getattr(provider, "node_models", None)
    model = (step[1].model if step is not None
             else model_for_node(models, NODE) or model_for_node(models, "implement") or provider.model)
    return Runner(mode="host", model=model or "", effort=effort or "high")


def hindrance(config: Any, root: Path, run_figures: list[str] | None, *, planned: bool = False) -> str:
    """Why this study gets no picture whatever is installed, or ``""``. ``planned``: asked before the run, when the chart of the
    set-up, which the analysis draws, is not there yet."""
    from generation._tables import TWO_COLUMN_FORMATS

    if str(getattr(config.execution, "sandbox", "") or "") == "docker":
        return IN_DOCKER
    if getattr(config, "step", None) is not None:       # each step is another start of FI, in a folder of its own
        return ONE_STEP
    if str(getattr(config.output, "paper_format", "") or "") in TWO_COLUMN_FORMATS:
        return TWO_COLUMNS
    if FILE in {Path(str(x)).name for x in run_figures or []}:
        return OWN_FILE
    return "" if planned or _flow._drawn_now(root, _flow._record(root)) else NO_CHART


def unable(runner: Any, stop: threading.Event | None = None) -> str:
    """Why the picture cannot be made on this computer now, or ``""``. Starts Blender for its version: call it in a thread, with
    ``stop`` to end it there."""
    from .drawing.find import blender_status

    if runner is None:
        return OTHER_MODEL
    if isinstance(runner, Runner) and not runner.launcher and shutil.which("claude") is None:
        return NO_CLAUDE
    blender, found = blender_status(stop=stop)
    return "" if blender is not None else NO_BLENDER.format(found=found)


# ------------------------------------------------------------------------------------------------------- texts, files, digests


def texts_of(root: Path, protocol: dict[str, Any] | None = None) -> dict[str, str]:
    """The texts the picture is made from and read against, by the name of their place in a prompt: the one place where a
    further text is added (and its file for the agent in :data:`TEXT_FILES`). ``protocol``: the plan's, before it is frozen."""
    return {"facts": facts_text(root, protocol), "more": _note.more(root, protocol)}


#: The file each text has in the agent's folder; ``more`` (the plan's formulas and constants) is for the writer of the note only.
TEXT_FILES = {"facts": "STUDY.md"}
NOTE_FILE = "NOTE.md"


def rests_on(texts: dict[str, str]) -> dict[str, str]:
    """What of the texts an outcome is kept for: while it is the same, the picture is not made again."""
    return {**texts, **({"more": _note.without_reasons(texts["more"])} if "more" in texts else {})}


def _kit_digest() -> str:
    """FI's drawing library as it stands on disk."""
    h = hashlib.sha256()
    for p in sorted([*DRAWING.glob("*.py"), DRAWING / "GUIDE.md"]):
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def key_of(texts: dict[str, str], prompts: dict[str, string.Template]) -> str:
    """What an outcome depends on: the texts (:func:`rests_on`), every prompt of the drawing and of the reading, and FI's code for both."""
    asked = {k: v.template for k, v in prompts.items() if k.startswith(TASK)}
    code = [p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob("setup_schematic*.py"))]
    return hashlib.sha256(json.dumps([rests_on(texts), asked, code, _kit_digest()], sort_keys=True).encode()).hexdigest()


def _text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _drop_folder(record: dict[str, Any] | None) -> None:
    """The agent's folder outside the study is not needed any more (only one FI made: its name is in the record)."""
    folder = str((record or {}).pop("folder", "") or "")
    if folder and Path(folder).parent.parent.name == "fi_agent_work":
        shutil.rmtree(Path(folder).parent, ignore_errors=True)


def _forget(root: Path, old: dict[str, Any] | None, *, all_files: bool = False) -> None:
    """Take the earlier picture out of ``figures/`` and ``.fi/`` (only the files its record says FI put there); ``all_files``:
    the record and the rounds too."""
    if old and _flow._ours(root, old, FILE):
        _paper_copy(root).unlink(missing_ok=True)
    _flow._forget_copy(root, old)
    (root / ".fi" / FILE).unlink(missing_ok=True)
    if all_files:
        _drop_folder(old)
        (root / ".fi" / RECORD).unlink(missing_ok=True)
        shutil.rmtree(root / ".fi" / WORK, ignore_errors=True)


def final(text: str, folder: Path, facts: str, note: str, stop: threading.Event | None = None) -> list[str]:
    """Draws the final picture of a scene file into ``folder`` with FI's own library: what must be repaired before anything is
    asked about it (``[]``: it can be read). Takes up to some minutes: call it in a thread."""
    d = str(folder).replace("\\", "/")
    os.makedirs(d, exist_ok=True)
    scene = f"{d}/scene.py"
    Path(scene).write_text(text, encoding="utf-8", newline="\n")
    if bad := _host.closed_form(text, _host.MUST):
        return bad
    if error := _host.render(scene, f"{d}/r", **_host.FINAL, limit=_host.FINAL_S, stop=stop)["error"]:
        return [error]
    page = _host.page(scene, f"{d}/r", f"{d}/figure", _host.PAGE_DPI, True, stop=stop)
    if page["error"]:
        return [page["error"]]
    rec = json.loads(Path(f"{d}/figure_scene.json").read_text(encoding="utf-8"))
    return ([f["text"] for f in page["faults"] if f["refuses"]] + _host.check_caption(page["caption"])
            + _host.check_words(rec, page["words"], facts + with_note(note)) + about_scale(rec) + coined(rec, note) + sketches(rec))


def drawn(folder: Path, texts: dict[str, str], note: dict[str, Any]) -> dict[str, Any]:
    """The final picture in ``folder`` as the reading takes it."""
    rec = json.loads((folder / "figure_scene.json").read_text(encoding="utf-8"))
    rec["index"] = str(folder / Path(rec["index"]).name).replace("\\", "/")  # the study may have been moved
    words = json.loads((folder / "figure.faults.json").read_text(encoding="utf-8")).get("words") or {}
    return dict(png=folder / "figure.png", facts=texts["facts"], rec=rec, words=words, note=note, lined=True, texts=texts)


def caption_of(v: dict[str, Any]) -> str:
    """The caption of the paper: the sentence or two of whoever drew it, then what FI knows of the drawing. Whether it is to
    scale stands in the picture."""
    rec, c, helps = v["rec"], copies(v["rec"]), drawn_only(v["rec"], v["words"])
    shown_as, said, groups = _seen.shown_names(rec), numbers(v["facts"], True), _list.groups(rec)

    def names(which: Callable[[dict[str, Any]], bool]) -> str:
        return ", ".join(dict.fromkeys(str(shown_as.get(g["name"]) or base(g["name"], c)).replace("*", "") for g in groups if which(g)))

    many = names(lambda g: g["count"] > 3 and g["count"] not in said and g["name"] not in helps)
    only = names(lambda g: g["name"] in helps)
    return " ".join([str(rec.get("caption") or "").strip(), "Drawn from the study's plan; it is not a result.",
                     "A chart of the study's settings, steps and results is in the supplement."]
                    + ([f"How many are drawn has no meaning for: {many}."] if many else [])
                    + ([f"Drawn only to help the eye, no part of the study: {only}."] if only else []))


# ------------------------------------------------------------------------------------------------------------------- the loop


class _CallsUsedUp(Exception):
    """The picture has cost as many model calls as it may."""


async def _in_thread(fn: Callable[..., Any], *args: Any) -> Any:
    """``fn(*args, stop)`` in a thread. When the drawing is cancelled, ``stop`` is set and the thread is waited for, so no
    program it started is left behind."""
    stop = threading.Event()
    task = asyncio.ensure_future(asyncio.to_thread(fn, *args, stop))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.wait({task})
        raise


class _Drawing:
    """One picture being made. Everything it knows between two steps is in ``record``, saved at each of them."""

    def __init__(self, root: Path, record: dict[str, Any], runner: Any, ask: _read.Ask, prompts: dict[str, string.Template],
                 texts: dict[str, str], log: Any) -> None:
        self.root, self.record, self.runner, self.ask = root, record, runner, ask
        self.prompts, self.texts, self.log = prompts, texts, log
        self.note: dict[str, Any] = {}

    # -- the record --

    def save(self) -> None:
        _flow._write_record(self.root, self.record, RECORD)

    def settle(self, why: str = "", *, retry: bool = False, **more: Any) -> None:
        """The outcome: a picture (no ``why``), or the chart stays and ``why`` says the reason."""
        _drop_folder(self.record)
        for name in ("session", "why"):
            self.record.pop(name, None)
        # The plan may have been frozen, its text the same, while the picture was made.
        self.record.update(more, done=True, retry=retry, drawn=not why, protocol_sha256=_flow._digest(_flow._protocol_file(self.root)),
                           **({"why": why} if why else {}))
        self.save()
        if self.log is not None:
            self.log.info("[figure 1] %s", f"{CHART}: {why}" if why else "the picture of the thing studied is ready")

    def count(self, node: str) -> dict[str, Any]:
        """One more model call, written down before it is made."""
        if len(self.record["calls"]) >= MAX_CALLS:
            raise _CallsUsedUp()
        call = {"node": node, "ok": None}
        self.record["calls"].append(call)
        self.save()
        return call

    def round_folder(self, n: int) -> Path:
        return self.root / ".fi" / WORK / f"round{n}"

    # -- the steps --

    async def go(self) -> None:
        rounds = self.record["rounds"]
        await self.write_note()
        while not self.record["done"]:
            last = rounds[-1] if rounds else {"state": "none"}
            if last["state"] == "drawing":                                   # the study stopped while the agent drew
                self.taken(last, "stopped")
            elif last["state"] == "written":
                folder = self.round_folder(last["n"])
                must = await _in_thread(final, (folder / "scene.py").read_text(encoding="utf-8"), folder, self.texts["facts"], _note.text(self.note))
                last.update(dict(state="judged", readable=False, refused=True, faults=must) if must else dict(state="drawn"))
                self.save()
            elif last["state"] == "drawn":
                await self.judge(last, "read")
            elif len(rounds) < ROUNDS:
                await self.agent_round(len(rounds) + 1)
            else:
                await self.once_more()

    async def write_note(self) -> None:
        """The build note, before anything is drawn. Its answer is kept beside the rounds, so a study that goes on asks nothing."""
        folder = self.root / ".fi" / WORK
        folder.mkdir(parents=True, exist_ok=True)
        try:
            got = await _read.answered("note", self.prompts[_note.PROMPT].substitute(self.texts), None,
                                       lambda reply: _note.judge(reply, self.texts["facts"]), folder, self.counted, [])
        except _read.NoAnswer as stop:
            self.unanswered(stop, NO_NOTE)
            return
        if got["void"]:
            self.settle(NO_NOTE)
            return
        self.note = got["note"]

    async def judge(self, entry: dict[str, Any], name: str) -> None:
        """One reading of a round's picture; accepted, it is the outcome. Refused only because answers could not be used, it is read
        once more, and then without an outcome."""
        out = await self.reading(entry, name)
        if out is not None and out["refused"] and not out["for_drawer"]:
            out = await self.reading(entry, name + "_2")
            if out is not None and out["refused"] and not out["for_drawer"]:
                self.settle(NOT_READ)
        if out is None or self.record["done"]:
            return
        entry.update(state="judged", readable=True, refused=out["refused"], faults=out["for_drawer"], wishes=out["wishes"])
        if out["refused"]:
            self.save()
            return
        picture = drawn(self.round_folder(entry["n"]), self.texts, self.note)
        shutil.copyfile(picture["png"], self.root / ".fi" / FILE)
        self.settle(png_sha256=_flow._digest(self.root / ".fi" / FILE), pdf_sha256=_flow._digest(picture["png"].with_suffix(".pdf")), caption=caption_of(picture), round=entry["n"])

    async def once_more(self) -> None:
        """The rounds are used up: the last picture, when it could be read, is read once more."""
        last = next((r for r in reversed(self.record["rounds"]) if r["state"] == "judged"), None)
        if last is not None and last["readable"]:
            await self.judge(last, "read_again")
        if not self.record["done"]:
            self.settle(NOT_PASSED if last is not None else NOT_DRAWN)

    async def counted(self, prompt: str, picture: bytes | None) -> str:
        """One question to the model that reads, counted."""
        call = self.count(READ_NODE)
        try:
            answer = await self.ask(prompt, picture)
            call["ok"] = True
            return answer
        except Exception:
            call["ok"] = False
            raise
        finally:
            self.save()

    def unanswered(self, stop: _read.NoAnswer, why: str) -> None:
        """The outcome when a question got no answer: the next analysis asks again, except for what will not change."""
        from .provider import ImageInputUnsupported

        if isinstance(stop.error, ImageInputUnsupported):
            self.settle(NO_PICTURES)
        else:
            self.settle(LIMIT if _read.for_good(stop.error) else why, retry=not isinstance(stop.error, _CallsUsedUp))

    async def reading(self, entry: dict[str, Any], name: str) -> dict[str, Any] | None:
        """``core/setup_schematic_read.py`` on this round's picture; ``None`` when it got no answer (the outcome is settled then)."""
        folder = self.round_folder(entry["n"])
        try:
            return await _read.read(drawn(folder, self.texts, self.note), folder / name, self.counted, self.prompts)
        except _read.NoAnswer as stop:
            self.unanswered(stop, NOT_READ)
            return None

    def given(self) -> dict[str, str]:
        """The files FI gives the agent, by name."""
        program = (DRAWING / "draw.py").read_text(encoding="utf-8")
        for name, value in (("FI_ROOT", DRAWING.parent.parent), ("FI_PYTHON", sys.executable)):
            line = f"{name} = {str(value).replace(os.sep, '/')!r}"
            program = re.sub(rf"(?m)^{name} = \"\"", lambda m: line, program, count=1)
        return {"draw.py": program, "GUIDE.md": (DRAWING / "GUIDE.md").read_text(encoding="utf-8"), NOTE_FILE: _note.text(self.note),
                **{TEXT_FILES[k]: v for k, v in self.texts.items() if k in TEXT_FILES}}

    def folder(self) -> Path:
        """The agent's own folder, outside the study, with FI's files as they should be."""
        kept = str(self.record.get("folder") or "")
        folder = Path(kept) if kept else Path(tempfile.gettempdir()) / "fi_agent_work" / uuid.uuid4().hex / "drawing"
        if not folder.is_dir():                                          # new, or cleared away since: a new conversation too
            folder.mkdir(parents=True)
            self.record.update(folder=str(folder), session="")
            earlier = (_text(self.round_folder(r["n"]) / "scene.py") for r in reversed(self.record["rounds"]))
            if (text := next((t for t in earlier if t is not None), None)) is not None:
                (folder / "scene.py").write_text(text, encoding="utf-8", newline="\n")
        for name, text in self.given().items():
            (folder / name).write_text(text, encoding="utf-8", newline="\n")
        return folder

    async def agent_round(self, n: int) -> None:
        """One round of the agent: from the task, or from what did not agree."""
        from .provider import _cli_fatal

        rounds, folder = self.record["rounds"], self.folder()
        judged = next((r for r in reversed(rounds) if r["state"] == "judged"), None)
        session = str(self.record.get("session") or "") if judged else ""
        prompt = self.prompts[TASK].substitute(self.texts)
        if judged:
            wishes = "\n".join(f"- {w}" for w in judged.get("wishes") or [])
            again = self.prompts[AGAIN].substitute(self.texts, faults="\n".join(f"- {f}" for f in judged["faults"]),
                                                   wishes=f"{WISHES}\n{wishes}" if wishes else "")
            prompt = again if session else f"{prompt}\n\n{again}"        # a new conversation knows nothing of the first
        entry = {"n": n, "state": "drawing", "before": _flow._digest(folder / "scene.py")}
        call = self.count(NODE)
        rounds.append(entry)
        self.save()
        kit, began = _kit_digest(), time.monotonic()
        try:
            out = await self.runner.run(prompt, cwd=folder, session_id=session or None, timeout_s=ROUND_S)
        except Exception as exc:  # noqa: BLE001 -- the tool could not be started, or broke off: one round without a picture
            out = RunnerOutput(exit_code=1, stderr_tail=f"{type(exc).__name__}: {exc}")
        failed = bool(out.exit_code) and not out.timed_out
        call["ok"] = not failed and not out.timed_out
        entry.update(seconds=round(time.monotonic() - began), usage=out.usage)
        if _kit_digest() != kit:
            if self.log is not None:
                self.log.warning("[figure 1] the files of FI's drawing library in %s were changed while the picture was "
                                 "drawn: restore them", DRAWING)
            self.settle(FAULT.format(error="its drawing library was changed"))
            return
        if failed and _cli_fatal(f"{out.message}\n{out.stderr_tail}"):
            rounds.pop()                                                 # counted as a call, not as a round of drawing
            self.settle(LIMIT, retry=True)
            return
        self.record["session"] = "" if failed else out.session_id or str(getattr(self.runner, "asked", "") or "")
        if failed:
            entry["error"] = " ".join(f"{out.message} {out.stderr_tail}".split())[-400:]
        self.taken(entry, "broken off" if failed else "time up" if out.timed_out else "done")

    def taken(self, entry: dict[str, Any], ended: str) -> None:
        """What a round left in the agent's folder. The scene file of a round that did not end by itself (``broken off``: an error;
        ``stopped``: the study was) counts only when it is another one than the round began with; one whose time was up is
        judged as it stands. A round the study was stopped in that left nothing is no round: its call stays counted."""
        folder = Path(str(self.record.get("folder") or "-"))
        entry["ended"] = ended
        if changed := [name for name, text in self.given().items() if folder.is_dir() and _text(folder / name) != text]:
            entry["changed_files"] = changed                             # noted only: FI draws with its own copies
        text, reason = _text(folder / "scene.py"), _text(folder / "NO_OBJECT")
        entry["state"] = "empty"
        if reason is not None:
            self.settle(NO_OBJECT, no_object=" ".join(reason.split())[:400])
            return
        if text is None and ended == "done":
            self.settle(NOT_DRAWN)
            return
        if text is not None and not (ended in ("broken off", "stopped") and _flow._digest(folder / "scene.py") == entry.get("before")):
            own = self.round_folder(entry["n"])
            shutil.rmtree(own, ignore_errors=True)
            own.mkdir(parents=True)
            (own / "scene.py").write_text(text, encoding="utf-8", newline="\n")
            entry["state"] = "written"
        elif ended == "stopped":
            self.record["rounds"].remove(entry)
        self.save()


async def draw(root: Path, *, runner: Any, ask: _read.Ask, prompts: dict[str, string.Template], hindered: str = "",
               texts: dict[str, str] | None = None, began: Callable[[], None] | None = None, log: Any = None) -> dict[str, Any]:
    """Make the picture for the quest at ``root`` into ``.fi/`` and write its record; returns the record. ``runner``: who draws
    (:func:`drawer`); ``ask``: one question to the model that reads; ``hindered``: why there is to be none; ``texts``: those of
    :func:`texts_of`, read here when not given; ``began``: called when there is something left to draw. Raises on a fault of
    FI's (:func:`draw_quietly` is the engine's call)."""
    root = Path(root)
    old = _flow._record(root, RECORD)
    record: dict[str, Any] = {"schema": SCHEMA, "file": FILE, "drawn": False, "done": False, "retry": False,
                              "protocol_sha256": _flow._digest(_flow._protocol_file(root)), "calls": [], "rounds": []}
    (root / ".fi").mkdir(parents=True, exist_ok=True)
    if hindered:
        _forget(root, old, all_files=True)
        record.update(done=True, retry=True, why=hindered)
        _flow._write_record(root, record, RECORD)
        return record
    texts = texts_of(root) if texts is None else texts
    key = key_of(texts, prompts)
    same = bool(old) and old.get("key") == key and old.get("schema") == SCHEMA
    if old and same and old.get("done") and not old.get("retry"):
        kept = {k: v for k, v in old.items() if k != "placed"} | {"protocol_sha256": record["protocol_sha256"]}
        png = root / ".fi" / WORK / f"round{old.get('round')}" / "figure.png"
        if kept.get("drawn") and _flow._digest(root / ".fi" / FILE) != kept.get("png_sha256") and png.is_file():
            shutil.copyfile(png, root / ".fi" / FILE)
        if not kept.get("drawn") or _flow._digest(root / ".fi" / FILE) == kept.get("png_sha256"):
            _flow._write_record(root, kept, RECORD)                      # shown from .fi/ until the write stage copies it again
            return kept
        same = False                                                     # the picture is gone: made anew
    _forget(root, old, all_files=not same)
    if old and same:                                                     # goes on with the rounds and the calls it has left
        record |= {k: old[k] for k in ("calls", "rounds", "folder", "session") if k in old}
    record["key"] = key
    work = _Drawing(root, record, runner, ask, prompts, texts, log)
    work.save()
    if why := await _in_thread(unable, runner):
        work.settle(why, retry=True)
        return record
    if began is not None:
        began()
    try:
        await work.go()
    except _CallsUsedUp:
        work.settle(NOT_PASSED if any(r["state"] == "judged" for r in record["rounds"]) else NOT_DRAWN)
    return record


async def draw_quietly(root: Path, *, on: bool, runner: Any = None, ask: _read.Ask | None = None,
                       prompts: dict[str, string.Template] | None = None, hindered: str = "",
                       texts: dict[str, str] | None = None, began: Callable[[], None] | None = None, log: Any = None) -> None:
    """:func:`draw` for the engine: a fault is recorded (one ``QUALITY.md`` line) and logged, never raised. ``on`` false: the
    config does not ask for a picture, so nothing is drawn or asked and an earlier one is taken away."""
    try:
        if not on:
            if (old := _flow._record(root, RECORD)) is not None:
                _forget(Path(root), old, all_files=True)
            return
        assert ask is not None and prompts is not None
        await draw(Path(root), runner=runner, ask=ask, prompts=prompts, hindered=hindered, texts=texts, began=began, log=log)
    except Exception as exc:  # noqa: BLE001 -- the picture is extra: a paper without it has the chart of the set-up
        settle_quietly(root, FAULT.format(error=type(exc).__name__), retry=False)
        if log is not None:
            log.warning("[figure 1] the picture of the thing studied could not be made (%r); the study goes on without it", exc)


def settle_quietly(root: Any, why: str, *, retry: bool = True, log: Any = None) -> None:
    """The chart stays, for ``why``, unless there is an outcome already. For the engine, which waits for the picture only so
    long (:data:`LATE`), and for a fault. Never raises."""
    try:
        root = Path(root)
        record = _flow._record(root, RECORD) or {"schema": SCHEMA, "file": FILE, "calls": [], "rounds": []}
        if record.get("done"):
            return
        (root / ".fi" / FILE).unlink(missing_ok=True)
        _drop_folder(record)
        record.pop("session", None)
        _flow._write_record(root, {**record, "drawn": False, "done": True, "retry": retry, "why": why}, RECORD)
        if log is not None:
            log.info("[figure 1] %s: %s", CHART, why)
    except Exception:  # noqa: BLE001 -- no record: no picture is shown, which is the same outcome
        pass


# --------------------------------------------------------------------------------------------------- what the rest of FI reads


def settled(root: Any) -> bool:
    """Whether the picture has an outcome, whatever it is (only an analysis takes one up again, never a rewrite)."""
    return bool((_flow._record(root, RECORD) or {}).get("done"))


def outdated(root: Any, texts: dict[str, str], prompts: dict[str, string.Template], hindered: str = "") -> bool:
    """Whether the outcome there is was made from other texts, prompts or drawing code than these, or there is to be no picture now
    (``hindered``) and one is shown."""
    record = _flow._record(root, RECORD) or {}
    return bool(record.get("drawn") if hindered else record.get("key") and record["key"] != key_of(texts, prompts))


def shown(root: Any) -> str | None:
    """The file name of the picture when the study shows it (``setup_flow.shown`` with this record), else ``None``."""
    return _flow.shown(root, RECORD)


def _not_shown(root: Path, record: dict[str, Any]) -> str:
    """Why a picture that was made and accepted is not shown (``setup_flow.shown`` says that it is not)."""
    if record.get("protocol_sha256") != _flow._digest(_flow._protocol_file(root)):
        return EARLIER_PLAN
    if _flow._digest(root / ".fi" / FILE) != record.get("png_sha256"):
        return FILE_GONE
    return FAULT.format(error="it is not in figures/")


def quality_line(root: Any) -> str | None:
    """The one line ``QUALITY.md`` gives when the config asked for the picture and the paper shows the chart of the set-up
    instead, saying why; ``None`` when the picture is shown, was not asked for, or there is no chart either (its own line says
    why: ``setup_flow.quality_line``)."""
    record = _flow._record(root, RECORD)
    if not record or shown(root) or not _flow.shown(root):
        return None
    why = str(record.get("why") or (_not_shown(Path(root), record) if record.get("drawn") else LATE))
    return f"{CHART}{'. ' if why.startswith('Blender') else ': '}{why}."


def place_quietly(root: Path, log: Any = None) -> None:
    """The write stage's call: the picture, when the study shows it, copied into ``figures/``, and its PDF where the paper's
    PDF takes a figure from (``figures/paper/``; its words are letters there, not pixels), unless it is not the file that was
    accepted. Never raises."""
    _flow.place_quietly(root, log, RECORD)
    try:
        record = _flow._record(root, RECORD) or {}
        pdf = Path(root) / ".fi" / WORK / f"round{record.get('round')}" / "figure.pdf"
        if shown(root):
            copy = _paper_copy(root)
            copy.unlink(missing_ok=True)                                 # one from before is not known to be the accepted one
            if pdf.is_file() and _flow._digest(pdf) == record.get("pdf_sha256"):
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pdf, copy)
            elif log is not None:
                log.warning("[figure 1] the PDF of the picture of the thing studied is missing or was changed after it was "
                            "accepted; the paper's PDF takes the PNG")
    except OSError as exc:                                               # the paper's PDF is then made from the PNG
        if log is not None:
            log.warning("[figure 1] the PDF of the picture of the thing studied could not be copied (%r)", exc)


def _paper_copy(root: Any) -> Path:
    from .plot_style import PAPER_DIRNAME

    return Path(root) / "figures" / PAPER_DIRNAME / f"{Path(FILE).stem}.pdf"


__all__ = ["AGAIN", "FILE", "LATE", "MAX_CALLS", "NODE", "READ_NODE", "RECORD", "ROUNDS", "ROUND_S", "Runner", "TASK",
           "caption_of", "draw", "draw_quietly", "drawer", "final", "hindrance", "key_of", "place_quietly", "quality_line",
           "settle_quietly", "settled", "shown", "texts_of", "unable"]
