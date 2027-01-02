"""The picture of the thing studied (``core/setup_schematic.py``): who draws it, the rounds, what goes back, what is kept, and
what stops it.

No model and no Blender: the one who draws and the one who reads are functions here, and FI's final picture is the stored one
of a small made-up scene (a cart with three crates and a pull to the right): ``tests/fixtures/drawing/cart_*``."""
from __future__ import annotations

import asyncio
import copy
import json
import shutil
import string
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from core import frozen_protocol, setup_flow
from core import setup_schematic as S
from core.agent_coder import RunnerOutput
from core.drawing import find
from core.provider import ImageInputUnsupported, ProviderLimitError
from tests.test_setup_schematic_read import FACTS, FIXTURE, NOTE, NOTE_SAID, ROOT, SIMPLE, WORDS, Reader, _sorted, _wrong

PROMPTS = {p.stem: string.Template(p.read_text(encoding="utf-8")) for p in (ROOT / "agents").glob("setup_schematic*.md")}
SCENE = (FIXTURE / "cart_scene.txt").read_text(encoding="utf-8")
RESULT = "pull.png"
TEXTS = {"facts": FACTS, "more": "F = m a"}
#: The questions of one picture that is accepted at once: its note, and four to the picture.
NOTE_CALLS, READ_CALLS = 1, 4
LIMIT_SAID = "You've hit your usage limit. Resets at 3pm."


# ---------------------------------------------------------------------------------------------------------- the stand-ins


@pytest.fixture(autouse=True)
def _here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A computer with Blender; the agent's folder inside the test's own."""
    monkeypatch.setattr(find, "blender_status", lambda *a, **k: ((Path("blender"), "5.3.0"), ""))
    monkeypatch.setattr(S.tempfile, "gettempdir", lambda: str(tmp_path / "temp"))
    monkeypatch.setattr(S, "texts_of", lambda root, *plan: TEXTS)


def _quest(tmp_path: Path, protocol: dict[str, Any] = SIMPLE) -> Path:
    root = tmp_path / "quest"
    (root / "figures").mkdir(parents=True)
    (root / ".fi").mkdir()
    (root / "figures" / RESULT).write_bytes(b"\x89PNG run figure")
    frozen_protocol.freeze(root, copy.deepcopy(protocol), approved_by="test", source="test")
    setup_flow.draw(root, [RESULT])
    return root


class Agent:
    """Who draws: in each round it does the next of ``acts``, a function of its folder that may write files and gives back how
    the round ended (``None``: it ended by itself)."""

    def __init__(self, *acts: Callable[[Path], RunnerOutput | BaseException | None]) -> None:
        self.acts, self.prompts, self.sessions, self.folders, self.asked = list(acts), [], [], [], ""

    async def run(self, prompt: str, *, cwd: Path, session_id: str | None, timeout_s: float) -> RunnerOutput:
        assert timeout_s == S.ROUND_S == 720
        self.prompts.append(prompt)
        self.sessions.append(session_id)
        self.folders.append(cwd)
        self.asked = session_id or f"talk-{len(self.prompts)}"
        out = self.acts.pop(0)(cwd)
        if isinstance(out, BaseException):
            raise out
        return out or RunnerOutput(session_id=self.asked, message="DONE", usage={"output_tokens": 5})


def scene(mark: str = "", **how: Any) -> Callable[[Path], RunnerOutput | None]:
    def act(folder: Path) -> RunnerOutput | None:
        (folder / "scene.py").write_text(SCENE + mark, encoding="utf-8")
        return RunnerOutput(**how) if how else None
    return act


def nothing(**how: Any) -> Callable[[Path], RunnerOutput | None]:
    return lambda folder: RunnerOutput(**how) if how else None


class Judge:
    """The model that writes the note (``notes``: its answers, the last one stays) and reads: each reading ends as ``verdicts`` says
    ("yes", "no", "void": its third question gets no usable answer, "wish": refused, and with something to wish for, or an error
    raised at its second question)."""

    def __init__(self, tmp_path: Path, *verdicts: Any) -> None:
        self.verdicts, self.calls, self.tmp, self.read = list(verdicts), 0, tmp_path, 0
        self.notes: list[Any] = [NOTE_SAID]
        self.prompts: list[str] = []

    async def __call__(self, prompt: str, picture: bytes | None) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        if prompt.startswith(PROMPTS["setup_schematic_note"].template.split("$")[0]):
            assert picture is None and "F = m a" in prompt.splitlines()[-1]
            said = self.notes.pop(0) if len(self.notes) > 1 else self.notes[0]
            if isinstance(said, BaseException):
                raise said
            return said if isinstance(said, str) else json.dumps(said)
        self.read += 1
        kind = next(q for q in S._read.QUESTIONS if prompt.startswith(PROMPTS[q.prompt].template.split("$")[0]))
        if kind.name == "call1":
            self.now = self.verdicts.pop(0)
        reader = Reader.__new__(Reader)
        reader.letters = self.letters
        answer = reader.good(kind.name, prompt)
        if kind.name == "call2" and isinstance(self.now, BaseException):
            raise self.now
        if kind.name == "call2" and self.now in ("no", "wish"):
            answer["bodies"]["2"] = {"role": "extra", "words": "none", "why": "No crate."}
        if kind.name == "call3" and self.now == "void":
            return "I cannot say."
        if kind.name == "call4" and self.now == "wish":
            answer = _wrong(other=[{"at": "crate", "what": "It has no lid."}])(answer)
        if kind.name == "call5":
            answer = _sorted("ideal")(answer)
        return json.dumps(answer)


@pytest.fixture
def final(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """FI's final picture without Blender: the stored one. ``must``: what each one needs repaired first."""
    import numpy as np
    from PIL import Image

    from core import setup_schematic_read as Q

    state = SimpleNamespace(must=[], texts=[])
    stored = tmp_path / "stored.png"
    high, wide = np.load(FIXTURE / "cart.npz")["top"].shape
    Image.fromarray(np.full((high, wide, 3), 200, np.uint8)).save(stored)
    Judge.letters = Q.with_lines(stored, "", tmp_path / "letters.png")

    def fake(text: str, folder: Path, facts: str, note: str, stop: threading.Event | None = None) -> list[str]:
        state.texts.append(text)
        assert note.startswith("## Where things go")
        must = state.must.pop(0) if state.must else []
        if not must:
            shutil.copy(stored, folder / "figure.png")
            shutil.copy(FIXTURE / "cart.npz", folder / "r.npz")              # the render keeps its own name beside the page
            shutil.copy(stored, folder / "r.png")
            (folder / "figure.pdf").write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Page /MediaBox [ 0 0 453.6 324 ] >> endobj\n")
            rec = json.loads((FIXTURE / "cart_scene.json").read_text(encoding="utf-8"))
            (folder / "figure_scene.json").write_text(json.dumps({**rec, "index": "elsewhere/r"}), encoding="utf-8")
            (folder / "figure.faults.json").write_text(json.dumps({"words": WORDS}), encoding="utf-8")
        return must

    monkeypatch.setattr(S, "final", fake)
    return state


def _draw(root: Path, agent: Any, judge: Any, **more: Any) -> dict[str, Any]:
    asyncio.run(S.draw_quietly(root, on=True, runner=agent, ask=judge, prompts=PROMPTS, **more))
    return _kept(root)


def _kept(root: Path) -> dict[str, Any]:
    return json.loads((root / ".fi" / S.RECORD).read_text(encoding="utf-8"))


def _nodes(record: dict[str, Any]) -> dict[str, int]:
    return {n: sum(c["node"] == n for c in record["calls"]) for n in (S.NODE, S.READ_NODE)}


# ---------------------------------------------------------------------------------------------------------------- the rounds


def test_a_picture_accepted_at_once_is_shown_with_fis_caption(tmp_path: Path, final: Any) -> None:
    root, agent, judge = _quest(tmp_path), Agent(scene()), Judge(tmp_path, "yes")
    record = _draw(root, agent, judge)
    assert record["drawn"] and record["done"] and _nodes(record) == {S.NODE: 1, S.READ_NODE: NOTE_CALLS + READ_CALLS}
    assert S.shown(root) == S.FILE and S.quality_line(root) is None
    assert record["caption"] == "A cart carries three crates and is pulled to the right. Drawn from the study's plan; it is not a result. " \
                                "A chart of the study's settings, steps and results is in the supplement."
    assert not agent.folders[0].parent.exists(), "the agent's folder outside the study is taken away"


def test_the_files_fis_own_blender_leaves_are_the_ones_the_reading_takes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The one round that is not a stand-in: FI's own final picture, then the reading of it."""
    monkeypatch.undo()
    found, why = find.blender_status()
    if found is None:
        pytest.skip(why)
    monkeypatch.setattr(S.tempfile, "gettempdir", lambda: str(tmp_path / "temp"))
    monkeypatch.setattr(S, "texts_of", lambda root, *plan: TEXTS)
    root, judge = _quest(tmp_path), Judge(tmp_path, "yes")

    async def reader(prompt: str, picture: bytes | None) -> str:
        if picture:
            Judge.letters = S._read.with_lines(root / ".fi" / S.WORK / "round1" / "figure.png", "", tmp_path / "letters.png")
        return await judge(prompt, picture)

    record = _draw(root, Agent(scene()), reader)
    assert record["drawn"] and S.shown(root) == S.FILE and _nodes(record) == {S.NODE: 1, S.READ_NODE: NOTE_CALLS + READ_CALLS}, record


def test_the_agent_gets_the_text_the_guide_and_a_program_that_starts_fis_own_python(tmp_path: Path, final: Any) -> None:
    seen: dict[str, str] = {}

    def look(folder: Path) -> None:
        seen.update({p.name: p.read_text(encoding="utf-8") for p in folder.iterdir()})
        scene()(folder)

    root, agent = _quest(tmp_path), Agent(look)
    _draw(root, agent, Judge(tmp_path, "yes"))
    assert set(seen) == {"draw.py", "GUIDE.md", "STUDY.md", "NOTE.md"} and seen["STUDY.md"] == FACTS
    assert "2. cart: A flat bed on wheels; the crates stand on it. [field]\n" in seen["NOTE.md"] and "F = m a" not in str(seen)
    import sys
    assert f"FI_ROOT = {ROOT.as_posix()!r}" in seen["draw.py"]
    assert f"FI_PYTHON = {Path(sys.executable).as_posix()!r}" in seen["draw.py"]
    compile(seen["draw.py"], "draw.py", "exec")
    assert not str(agent.folders[0]).startswith(str(root)), "the agent does not work inside the study"


@pytest.mark.parametrize("returns", [1, 2])
def test_what_does_not_agree_goes_back_to_the_same_conversation(tmp_path: Path, final: Any, returns: int) -> None:
    root = _quest(tmp_path)
    agent, judge = Agent(*(scene(f"# {i}\n") for i in range(returns + 1))), Judge(tmp_path, *["no"] * returns, "yes")
    record = _draw(root, agent, judge)
    assert record["drawn"] and record["round"] == returns + 1 and len(agent.prompts) == returns + 1
    assert agent.sessions == [None] + ["talk-1"] * returns
    assert '- [text] Thing "crate (3 of them)' in agent.prompts[1] and "No crate." in agent.prompts[1]
    assert "# Your task" not in agent.prompts[1]
    assert final.texts[-1].endswith(f"# {returns}\n")


def test_what_the_library_finds_goes_back_without_a_reading(tmp_path: Path, final: Any) -> None:
    final.must = [["The words 'cart' are cut off at the edge of the page."]]
    root, agent = _quest(tmp_path), Agent(scene(), scene("# 2\n"))
    record = _draw(root, agent, Judge(tmp_path, "yes"))
    assert record["drawn"] and _nodes(record) == {S.NODE: 2, S.READ_NODE: NOTE_CALLS + READ_CALLS}
    assert "- The words 'cart' are cut off" in agent.prompts[1]


@pytest.mark.parametrize("last, drawn", [("yes", True), ("no", False)])
def test_after_the_last_round_a_refused_picture_is_read_once_more(tmp_path: Path, final: Any, last: str, drawn: bool) -> None:
    root, agent = _quest(tmp_path), Agent(scene(), scene("# 2\n"), scene("# 3\n"))
    record = _draw(root, agent, Judge(tmp_path, "no", "no", "no", last))
    assert record["drawn"] is drawn and len(agent.prompts) == 3 and len(final.texts) == 3
    assert (S.shown(root) is None) is not drawn
    line = S.quality_line(root)
    assert line is None if drawn else line == (
        "Figure 1 is a chart of the set-up: a picture of the thing studied was made, but it did not agree with the text of the "
        "study, so it is not shown.")


def test_an_answer_that_is_no_answer_never_goes_back_to_who_draws(tmp_path: Path, final: Any) -> None:
    """A slip of the reader is no fault of the picture: the picture is read once more as it is."""
    root, agent, judge = _quest(tmp_path), Agent(scene()), Judge(tmp_path, "void", "yes")
    record = _draw(root, agent, judge)
    assert record["drawn"] and len(agent.prompts) == 1 and judge.read == 2 * READ_CALLS + 1
    root, agent, judge = _quest(tmp_path / "b"), Agent(scene()), Judge(tmp_path, "void", "void")
    record = _draw(root, agent, judge)
    assert not record["drawn"] and record["why"] == S.NOT_READ and not record["retry"] and len(agent.prompts) == 1


def test_a_fault_goes_back_without_the_slips_of_the_reader_and_with_what_would_be_better(tmp_path: Path, final: Any) -> None:
    class Slips(Judge):
        async def __call__(self, prompt: str, picture: bytes | None) -> str:
            said = await super().__call__(prompt, picture)
            return "I cannot say." if self.now_is("wish") and "`places`" in prompt else said

        def now_is(self, verdict: str) -> bool:
            return getattr(self, "now", "") == verdict

    root, agent = _quest(tmp_path), Agent(scene(), scene("# 2\n"))
    record = _draw(root, agent, Slips(tmp_path, "wish", "yes"))
    back = agent.prompts[1]
    read = json.loads((root / ".fi" / S.WORK / "round1" / "read" / "gate.json").read_text(encoding="utf-8"))
    assert len(read["void"]) == 2 and read["faults"][-1].startswith("[void]")
    assert record["drawn"] and record["rounds"][0]["wishes"] == ["'crate': It has no lid."]
    assert "No crate." in back and "no answer" not in back and "[void]" not in back
    assert back.endswith(f"{S.WISHES}\n- 'crate': It has no lid.\n")
    alone = Agent(scene(), scene("# 2\n"))
    _draw(_quest(tmp_path / "b"), alone, Judge(tmp_path, "no", "yes"))
    assert S.WISHES not in alone.prompts[1]


def test_the_note_is_written_once_before_the_first_round(tmp_path: Path, final: Any) -> None:
    root, judge = _quest(tmp_path), Judge(tmp_path, "no", "yes")
    judge.notes = ["I cannot say.", NOTE_SAID]                              # an answer that is no note is asked for once more
    record = _draw(root, Agent(scene(), scene("# 2\n")), judge)
    assert record["drawn"] and judge.calls == 2 + 2 * READ_CALLS and [c["node"] for c in record["calls"]][:3] == [S.READ_NODE, S.READ_NODE, S.NODE]
    asked = [p for p in judge.prompts if "\n# The note\n" in p]
    assert len(asked) == 2 and all("2. cart: A flat bed on wheels; the crates stand on it. [field]\n" in p for p in asked)


@pytest.mark.parametrize("said, why, retry, asked", [
    ("I cannot say.", S.NO_NOTE, False, 2), (ProviderLimitError(LIMIT_SAID), S.LIMIT, True, 1), (RuntimeError("closed"), S.NO_NOTE, True, 2)])
def test_without_a_note_nothing_is_drawn(tmp_path: Path, final: Any, said: Any, why: str, retry: bool, asked: int) -> None:
    root, agent, judge = _quest(tmp_path), Agent(), Judge(tmp_path)
    judge.notes = [said]
    record = _draw(root, agent, judge)
    assert not record["drawn"] and record["why"] == why and record["retry"] is retry and judge.calls == asked == len(record["calls"])
    assert agent.prompts == [] and "Figure 1 is a chart of the set-up" in str(S.quality_line(root))


def test_a_last_picture_that_could_not_be_read_is_not_read_once_more(tmp_path: Path, final: Any) -> None:
    final.must = [["a fault"]] * 3
    root, judge = _quest(tmp_path), Judge(tmp_path)
    assert not _draw(root, Agent(scene(), scene(), scene()), judge)["drawn"] and judge.read == 0


def test_a_text_that_names_nothing_to_draw_keeps_the_chart(tmp_path: Path, final: Any) -> None:
    def none(folder: Path) -> None:
        (folder / "NO_OBJECT").write_text("Only rates are compared.", encoding="utf-8")

    root, judge = _quest(tmp_path), Judge(tmp_path)
    record = _draw(root, Agent(none), judge)
    assert not record["drawn"] and record["no_object"] == "Only rates are compared." and judge.read == 0
    assert "there is nothing to draw" in str(S.quality_line(root)) and setup_flow.shown(root) == setup_flow.FILE


def test_an_agent_that_ends_without_a_scene_file_is_not_asked_again(tmp_path: Path, final: Any) -> None:
    root, agent = _quest(tmp_path), Agent(nothing())
    record = _draw(root, agent, Judge(tmp_path))
    assert not record["drawn"] and record["why"] == S.NOT_DRAWN and len(agent.prompts) == 1


def test_a_round_stopped_on_time_is_judged_as_it_stands_and_the_conversation_goes_on(tmp_path: Path, final: Any) -> None:
    root, agent = _quest(tmp_path), Agent(scene(exit_code=-1, timed_out=True), scene("# 2\n"))
    record = _draw(root, agent, Judge(tmp_path, "no", "yes"))
    assert record["drawn"] and agent.sessions == [None, "talk-1"] and record["rounds"][0]["ended"] == "time up"


def test_a_round_stopped_on_time_before_any_scene_file_starts_again(tmp_path: Path, final: Any) -> None:
    root, agent = _quest(tmp_path), Agent(nothing(exit_code=-1, timed_out=True), scene())
    assert _draw(root, agent, Judge(tmp_path, "yes"))["drawn"]
    assert agent.sessions == [None, None] and agent.prompts[0] == agent.prompts[1]


def test_a_round_that_broke_off_counts_and_the_next_one_is_a_new_conversation_that_is_told_everything(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    agent = Agent(scene(), nothing(exit_code=1, stderr_tail="connection reset"), scene("# 3\n"))
    record = _draw(root, agent, Judge(tmp_path, "no", "yes"))
    assert record["drawn"] and [r["state"] for r in record["rounds"]] == ["judged", "empty", "judged"]
    assert agent.sessions == [None, "talk-1", None]
    assert "# Your task" in agent.prompts[2] and "No crate." in agent.prompts[2]


def test_an_agent_that_cannot_be_started_keeps_the_chart(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    record = _draw(root, Agent(*(lambda f: OSError("no such program"),) * 3), Judge(tmp_path))
    assert not record["drawn"] and record["why"] == S.NOT_DRAWN and len(record["rounds"]) == 3


def test_files_of_fi_the_agent_changed_are_put_back_and_noted(tmp_path: Path, final: Any) -> None:
    def meddle(folder: Path) -> None:
        (folder / "STUDY.md").write_text("A cart without crates.", encoding="utf-8")
        scene()(folder)

    seen: list[str] = []

    def look(folder: Path) -> None:
        seen.append((folder / "STUDY.md").read_text(encoding="utf-8"))
        scene("# 2\n")(folder)

    record = _draw(_quest(tmp_path), Agent(meddle, look), Judge(tmp_path, "no", "yes"))
    assert record["rounds"][0]["changed_files"] == ["STUDY.md"] and seen == [FACTS]


def test_a_changed_drawing_library_ends_the_drawing(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    kit = tmp_path / "kit"
    kit.mkdir()
    for name in ("draw.py", "GUIDE.md", "page.py"):
        shutil.copy(S.DRAWING / name, kit / name)
    monkeypatch.setattr(S, "DRAWING", kit)

    def reach(folder: Path) -> None:
        (kit / "page.py").write_text("pass\n", encoding="utf-8")
        scene()(folder)

    root = _quest(tmp_path)
    record = _draw(root, Agent(reach), Judge(tmp_path))
    assert not record["drawn"] and "library was changed" in record["why"] and final.texts == []


# ------------------------------------------------------------------------------------------------ limits, missing things, faults


def test_a_usage_limit_of_the_agent_ends_the_drawing_and_is_taken_up_again_at_the_next_analysis(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    record = _draw(root, Agent(scene(), nothing(exit_code=1, message=LIMIT_SAID)), Judge(tmp_path, "no"))
    assert not record["drawn"] and record["retry"] and record["why"] == S.LIMIT and "usage limit" in str(S.quality_line(root))
    agent = Agent(scene("# 2\n"))
    record = _draw(root, agent, Judge(tmp_path, "yes"))
    assert record["drawn"] and [r["n"] for r in record["rounds"]] == [1, 2] and _nodes(record)[S.NODE] == 3
    assert "No crate." in agent.prompts[0] and "# Your task" in agent.prompts[0]


@pytest.mark.parametrize("error, why, retry", [
    (ProviderLimitError(LIMIT_SAID), S.LIMIT, True), (RuntimeError("closed"), S.NOT_READ, True),
    (ImageInputUnsupported("no pictures"), S.NO_PICTURES, False)])
def test_a_reading_without_an_answer_is_neither_accepted_nor_refused(tmp_path: Path, final: Any, error: Any, why: str, retry: bool) -> None:
    root, agent = _quest(tmp_path), Agent(scene())
    record = _draw(root, agent, Judge(tmp_path, error))
    assert not record["drawn"] and record["why"] == why and record["retry"] is retry
    assert len(agent.prompts) == 1 and record["rounds"][0]["state"] == "drawn", "nothing goes back to the agent"
    if retry:                                                               # the questions answered already are not asked again
        judge = Judge(tmp_path)
        judge.now = "yes"
        assert _draw(root, Agent(), judge)["drawn"] and judge.calls == 3


def test_without_blender_no_model_is_called_and_the_line_says_what_to_install(tmp_path: Path, final: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(find, "blender_status", lambda *a, **k: (None, "Blender 5 or newer is not installed (looked on PATH)."))
    root, agent, judge = _quest(tmp_path), Agent(), Judge(tmp_path)
    record = _draw(root, agent, judge)
    assert record["calls"] == [] and agent.prompts == [] and judge.calls == 0
    assert S.quality_line(root) == (
        "Figure 1 is a chart of the set-up. Blender 5 or newer is not installed (looked on PATH). For a picture of the thing studied, "
        "install Blender 5 or newer (free, about 1 GB, blender.org); FI then uses it by itself.")
    monkeypatch.setattr(find, "blender_status", lambda *a, **k: ((Path("blender"), "5.3.0"), ""))
    assert _draw(root, Agent(scene()), Judge(tmp_path, "yes"))["drawn"], "installed since: the next analysis draws"


def test_a_study_that_uses_another_agent_keeps_the_chart(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    record = _draw(root, None, Judge(tmp_path))
    assert not record["drawn"] and record["calls"] == []
    line = str(S.quality_line(root))
    assert "this study's model is another one" in line and "`setup_schematic` under `provider.node_providers`" in line and "installed" not in line


def test_a_computer_without_claude_keeps_the_chart_and_says_that_it_is_not_installed(tmp_path: Path, final: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(S.shutil, "which", lambda name: None)
    root = _quest(tmp_path)
    record = _draw(root, S.Runner(mode="host"), Judge(tmp_path))
    line = str(S.quality_line(root))
    assert not record["drawn"] and record["calls"] == [] and "not installed on this computer" in line and "another one" not in line


def _config(name: str = "claude_cli", nodes: dict[str, Any] | None = None, **more: Any) -> Any:
    from core.config import Config, OutputConfig, ProviderConfig

    return Config(topic="t", title="t", provider=ProviderConfig(name=name, **({"node_providers": nodes} if nodes else {}), **more),
                  output=OutputConfig())


def test_who_draws_may_write_its_scene_and_run_the_drawing_program_only() -> None:
    from core.agent_coder import HOST_COMMANDS, ClaudeCliRunner

    args = S.Runner(mode="host").claude_args(session_id="s", resume=False)
    allowed = args[args.index("--allowedTools") + 1: args.index("--session-id")]
    assert allowed == ["Bash(python draw.py)", "Bash(python3 draw.py)", "Edit(scene.py)", "Edit(NO_OBJECT)"]
    assert args[args.index("--permission-mode") + 1] == "default" and "--restricted" in args
    assert args[args.index("--permission-prompts") + 1] == "none"
    coder = ClaudeCliRunner(mode="host").claude_args(session_id="s", resume=False)          # who writes code keeps what it had
    assert set(HOST_COMMANDS) <= set(coder) and coder[coder.index("--permission-mode") + 1] == "acceptEdits"


def test_who_draws_follows_the_persons_settings() -> None:
    def who(config: Any, agent: bool = True) -> tuple[str, str] | None:
        runner = S.drawer(config, agent)
        return (runner.model, runner.effort) if runner is not None else None

    assert who(_config(model="model-a", reasoning_effort="low")) == ("model-a", "low")
    assert who(_config(model="model-a", node_models={"setup_schematic": "model-b"})) == ("model-b", "high")
    assert who(_config("codex_cli", model="other")) is None
    assert who(_config("codex_cli", {"setup_schematic": {"name": "claude_cli", "model": "model-c"}}, model="other")) == ("model-c", "high")
    assert who(_config(nodes={"setup_schematic": {"name": "codex_cli", "model": "other"}}, model="model-a")) is None
    assert who(_config(nodes={"implement": {"name": "codex_cli", "model": "other"}}, model="model-a")) is None
    assert who(_config("openai", model="other")) == ("", "high"), "its code is written by the Claude agent"
    assert who(_config("openai", model="other"), agent=False) is None


def test_studies_that_get_no_picture_whatever_is_installed(tmp_path: Path) -> None:
    from core.config import StepConfig

    root, config = _quest(tmp_path), _config(model="m")
    assert S.hindrance(config, root, [RESULT]) == ""
    config.step = StepConfig(name="analysis", after=tmp_path)
    assert S.hindrance(config, root, [RESULT]) == S.hindrance(config, root, [], planned=True) == S.ONE_STEP
    config.step = None
    assert S.hindrance(config, root, [RESULT, f"figures/{S.FILE}"]) == S.OWN_FILE
    config.output.paper_format = "ieee_access"
    assert S.hindrance(config, root, []) == S.TWO_COLUMNS
    config.execution.sandbox = "docker"
    assert S.hindrance(config, root, []) == S.IN_DOCKER
    setup_flow.place_quietly(root)
    (root / "figures" / setup_flow.FILE).unlink()                           # a run empties figures/: the chart is still FI's
    assert S.hindrance(_config(model="m"), root, []) == ""
    (root / ".fi" / setup_flow.RECORD).unlink()
    assert S.hindrance(_config(model="m"), root, []) == S.NO_CHART


def test_a_study_that_gets_no_picture_makes_no_call_and_says_why(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    assert _draw(root, Agent(scene()), Judge(tmp_path, "yes"))["drawn"]
    record = _draw(root, Agent(), Judge(tmp_path), hindered=S.TWO_COLUMNS)
    assert record["calls"] == [] and S.shown(root) is None and "two-column" in str(S.quality_line(root))
    assert not (root / ".fi" / S.FILE).exists()


def test_a_fault_of_fi_is_recorded_and_raises_nothing(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(S, "caption_of", lambda v: 1 / 0)
    root = _quest(tmp_path)
    record = _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    assert not record["drawn"] and S.shown(root) is None and not (root / ".fi" / S.FILE).exists()
    assert S.quality_line(root) == "Figure 1 is a chart of the set-up: FI could not make the picture of the thing studied (ZeroDivisionError)."


def test_a_study_without_a_frozen_plan_raises_nothing(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    root = tmp_path / "bare"
    (root / ".fi").mkdir(parents=True)
    assert not _draw(root, Agent(), Judge(tmp_path))["drawn"] and S.quality_line(root) is None


# ------------------------------------------------------------------------------------------------------ stop, resume, reuse


class _Stop(BaseException):
    """The study is stopped here: nothing after this point runs."""


def _stops_at(point: str, root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """Runs a drawing that would be refused once and then accepted, and stops it at ``point``: the calls of each kind made."""
    agent, judge = Agent(scene(), scene("# 2\n")), Judge(tmp_path, "no", "yes")
    with monkeypatch.context() as m:
        if point == "agent":
            agent.acts[0] = lambda folder: _Stop()
        elif point == "agent, scene written":
            agent.acts[0] = lambda folder: scene()(folder) or _Stop()
        elif point == "final picture":
            m.setattr(S, "final", lambda *a: (_ for _ in ()).throw(_Stop()))
        elif point == "reading":
            judge.verdicts[0] = _Stop()
        elif point == "second round":
            agent.acts[1] = lambda folder: _Stop()
        with pytest.raises(_Stop):
            asyncio.run(S.draw_quietly(root, on=True, runner=agent, ask=judge, prompts=PROMPTS))
    return len(agent.prompts), judge.calls


@pytest.mark.parametrize("point, rounds_left", [
    ("agent", 3), ("agent, scene written", 2), ("final picture", 2), ("reading", 2), ("second round", 2)])
def test_a_stopped_study_goes_on_where_it_was_with_every_call_counted(tmp_path: Path, final: Any, monkeypatch: Any, point: str,
                                                                      rounds_left: int) -> None:
    root = _quest(tmp_path)
    drawn_, read = _stops_at(point, root, tmp_path, monkeypatch)
    record = _kept(root)
    assert not record["done"] and _nodes(record) == {S.NODE: drawn_, S.READ_NODE: read} and S.shown(root) is None
    agent = Agent(*(scene(f"# again {i}\n") for i in range(3)))
    judge = Judge(tmp_path, *["no"] * 9)
    judge.now = "no"                                                        # a reading that goes on with its second question
    record = _draw(root, agent, judge)
    assert record["done"] and not record["drawn"] and len(agent.prompts) == rounds_left
    assert _nodes(record) == {S.NODE: drawn_ + len(agent.prompts), S.READ_NODE: read + judge.calls}
    assert len(record["rounds"]) == S.ROUNDS


def test_a_round_the_study_was_stopped_in_is_drawn_again_but_not_without_end(tmp_path: Path, final: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(S, "MAX_CALLS", 6)
    root = _quest(tmp_path)
    for _ in range(5):                                                      # with the note's question: six calls
        _stops_at("agent", root, tmp_path, monkeypatch)
    record = _draw(root, Agent(), Judge(tmp_path))
    assert record["done"] and not record["retry"] and record["why"] == S.NOT_DRAWN and len(record["calls"]) == 6 and record["rounds"] == []


def test_the_same_study_makes_no_call_again_whatever_the_outcome_was(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    S.place_quietly(root)
    (root / "figures" / S.FILE).unlink()                                    # a run empties figures/
    agent, judge = Agent(), Judge(tmp_path)
    record = _draw(root, agent, judge)
    assert record["drawn"] and agent.prompts == [] and judge.calls == 0 and "placed" not in record
    assert S.shown(root) == S.FILE
    (root / ".fi" / S.FILE).unlink()
    assert _draw(root, agent, judge)["drawn"] and S.shown(root) == S.FILE, "taken from its round again"


def test_a_refused_picture_is_not_made_again_for_the_same_study(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    _draw(root, Agent(nothing()), Judge(tmp_path))
    agent = Agent()
    assert _draw(root, agent, Judge(tmp_path))["why"] == S.NOT_DRAWN and agent.prompts == []


def test_changed_texts_are_drawn_anew(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path)
    first = _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    monkeypatch.setattr(S, "texts_of", lambda r, *plan: TEXTS | {"facts": FACTS + " It is made of wood."})
    agent = Agent(scene())
    record = _draw(root, agent, Judge(tmp_path, "yes"))
    assert len(agent.prompts) == 1 and record["key"] != first["key"] and _nodes(record) == {S.NODE: 1, S.READ_NODE: NOTE_CALLS + READ_CALLS}


def test_a_changed_formula_is_drawn_anew_and_a_reworded_reason_for_it_is_not() -> None:
    def key(more: str) -> str:
        return S.key_of({"facts": FACTS, "more": f"# The formulas of its plan\n{more}\n\n# The constants of its plan\nm = 3"}, PROMPTS)

    first = key("- F = m a  (Newton's law (the second))\n- W = F s")
    assert first == key("- F = m a  (the law of motion)\n- W = F s") == key("- F = m a\n- W = F s  (work)")
    assert first != key("- F = 2 m a  (Newton's law (the second))\n- W = F s")


def test_a_changed_prompt_or_library_is_another_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    texts = {"facts": FACTS}
    key = S.key_of(texts, PROMPTS)
    assert key == S.key_of(texts, {**PROMPTS, "write": string.Template("other")})
    assert key != S.key_of(texts, {**PROMPTS, "setup_schematic_read_text": string.Template("other")})
    monkeypatch.setattr(S, "_kit_digest", lambda: "other")
    assert key != S.key_of(texts, PROMPTS)


def test_an_amended_plan_with_the_same_text_keeps_its_picture(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    plan = root / "needs" / "FROZEN_PROTOCOL.json"
    plan.write_text(plan.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert S.shown(root) is None, "drawn for another plan until the next analysis has looked"
    assert S.quality_line(root) is None, "the chart is of that plan too"
    setup_flow.draw(root, [RESULT])
    assert S.quality_line(root) == ("Figure 1 is a chart of the set-up: the picture of the thing studied was made for an earlier "
                                    "version of the study's plan.")
    agent = Agent()
    _draw(root, agent, Judge(tmp_path))
    assert S.shown(root) == S.FILE and agent.prompts == []


def test_a_picture_that_is_late_is_taken_up_again_only_by_the_next_analysis(tmp_path: Path, final: Any, monkeypatch: Any) -> None:
    root = _quest(tmp_path)
    _stops_at("reading", root, tmp_path, monkeypatch)
    assert not S.settled(root)
    S.settle_quietly(root, S.LATE)
    assert S.settled(root) and "was not ready in time" in str(S.quality_line(root)) and S.shown(root) is None
    judge = Judge(tmp_path)
    judge.now = "yes"
    record = _draw(root, Agent(), judge)
    assert record["drawn"] and judge.calls == 3
    S.settle_quietly(root, S.LATE)
    assert S.shown(root) == S.FILE, "an outcome that is there stays"


def test_turning_the_key_off_takes_an_earlier_picture_away(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    S.place_quietly(root)
    assert (root / "figures" / S.FILE).is_file()
    asyncio.run(S.draw_quietly(root, on=False))
    assert not (root / "figures" / S.FILE).exists() and not (root / ".fi" / S.RECORD).exists()
    assert not (root / ".fi" / S.WORK).exists() and S.shown(root) is None and S.quality_line(root) is None


def test_a_cancelled_drawing_waits_for_the_program_it_started(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The render runs in a thread: cancelling the task alone would leave it, and Blender, running beside the study's next step."""
    ended: list[float] = []

    def slow(text: str, folder: Path, facts: str, note: str, stop: threading.Event) -> list[str]:
        stop.wait(30)
        time.sleep(0.2)
        ended.append(time.monotonic())
        return ["stopped"]

    monkeypatch.setattr(S, "final", slow)
    root = _quest(tmp_path)

    async def main() -> float:
        task = asyncio.create_task(S.draw_quietly(root, on=True, runner=Agent(scene()), ask=Judge(tmp_path), prompts=PROMPTS))
        while not (root / ".fi" / S.WORK / "round1" / "scene.py").is_file():
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return time.monotonic()

    began = time.monotonic()
    done = asyncio.run(main())
    assert ended and ended[0] <= done and done - began < 20
    assert _kept(root)["rounds"][0]["state"] == "written", "the next start draws it again"


def test_the_calls_of_one_picture_have_an_end(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(S, "MAX_CALLS", 8)
    root, agent, judge = _quest(tmp_path), Agent(*[scene()] * 3), Judge(tmp_path, *["no"] * 4)
    record = _draw(root, agent, judge)
    assert record["done"] and not record["retry"] and len(record["calls"]) == 8 == len(agent.prompts) + judge.calls


# ------------------------------------------------------------------------------------------------------------- FI's caption


def test_the_caption_says_what_has_no_meaning_in_the_picture(tmp_path: Path, final: Any) -> None:
    final_folder = tmp_path / "round"
    final_folder.mkdir()
    S.final("", final_folder, FACTS, "## Where things go")
    v = S.drawn(final_folder, {"facts": "A cart carries crates on a floor."}, NOTE)
    crates = next(g for g in v["rec"]["objects"] if g["name"] == "crate")
    crates["count"] = 5
    v["words"] = {**WORDS, "cart": "only for the drawing"}
    assert S.caption_of(v) == (
        "A cart carries three crates and is pulled to the right. Drawn from the study's plan; it is not a result. A chart of "
        "the study's settings, steps and results is in the supplement. How many are drawn has no meaning for: crate. Drawn only to help the eye, no part of the study: cart.")
    v["facts"] = "A cart carries five crates."
    assert "no meaning" not in S.caption_of(v)


# ------------------------------------------------------------------------ the engine: beside the study's work, one Figure 1

STATE = {"figures": [RESULT], "figure_records": {RESULT: {"axes": [{"ylabel": "Pull needed", "series": [
    {"label": "dry", "min": 1.0, "max": 9.0, "shows": "yes"}]}]}}}
DRAFT = ("# T\n\n## Introduction\n\nWhy it matters.\n\n## Method\n\nFigure 1 shows what is studied.\n\n"
         "## Results\n\nFigure 2 shows the pull rising with the load.\n\n## References\n\n1. A cited paper.\n")
RUN: dict[str, Any] = {"result_json": {"pull": 0.4}, "exec_result": {"returncode": 0}, "design": {}, "topic": "t", "title": "t",
                       "iteration": 0, **STATE}


class Study:
    """One engine at the analysis and the write step, with the stand-ins for who draws and who reads."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: Any, judge: Any) -> None:
        from tests.test_fi_places_figures import _engine

        self.root = _quest(tmp_path)
        (self.root / ".fi" / setup_flow.RECORD).unlink()                     # the analysis draws it
        (self.root / "paper").mkdir()
        self.eng: Any = _engine(self.root)
        self.eng.config.output.system_schematic = True
        self.asked: list[str] = []
        self.tried_beside: list[bool] = []
        monkeypatch.setattr(S, "drawer", lambda config, agent_mode: agent)

        async def chat(prompt: Any, *, node: Any = None, temperature: Any = None) -> str:
            self.asked.append(str(prompt))
            return DRAFT if str(node).startswith("write") else json.dumps({"summary": "s", "key_findings": [], "next_step": "publish"})

        async def messages(content: Any, *, temperature: float = 0.2, node: Any = None, tolerated: bool = False) -> str:
            assert node == S.READ_NODE and tolerated and temperature == 0.0
            body = content[0]["content"]
            return await judge(body if isinstance(body, str) else body[1]["text"], None if isinstance(body, str) else b"")

        async def clean_try() -> None:
            self.tried_beside.append(self.drawing())

        self.eng._chat = chat
        if judge is not None:
            self.eng._chat_messages = messages
        self.eng._check_code_project = clean_try
        self.eng._writing_skills_block = lambda state: ""
        self.eng._resolve_write_persona = lambda state: ""

    def drawing(self) -> bool:
        task = self.eng.__dict__.get("_picture_task")
        return task is not None and not task.done()

    async def analyse_and_write(self) -> str:
        await self.eng._node_analyze(dict(RUN))
        patch = await self.eng._node_write(dict(RUN))
        return Path(patch["paper_md"]).read_text(encoding="utf-8")


def _hangs(stopped: list[str]) -> Any:
    """An agent that never ends; it counts its starts (``begun``) and notes that it was stopped."""
    async def run(prompt: str, **kw: Any) -> RunnerOutput:
        agent.begun += 1
        try:
            await asyncio.sleep(600)
        except asyncio.CancelledError:
            await asyncio.sleep(0.2)                                         # what ending its programs takes
            stopped.append("agent")
            raise
        return RunnerOutput()
    agent = SimpleNamespace(run=run, asked="", begun=0)
    return agent


def _numbers(root: Path) -> dict[str, int]:
    from core.engine import _figure_numbers

    return _figure_numbers({**STATE, "quest_root": str(root)})  # type: ignore[typeddict-item]


@pytest.mark.parametrize("outcome", ["picture", "refused", "late"])
def test_the_result_figure_has_the_same_number_whatever_becomes_of_the_picture(tmp_path: Path, final: Any, monkeypatch: Any, outcome: str) -> None:
    from core import engine_analyze

    stopped: list[str] = []
    agent = {"picture": Agent(scene()), "refused": Agent(nothing()), "late": _hangs(stopped)}[outcome]
    if outcome == "late":
        monkeypatch.setattr(engine_analyze, "PICTURE_WAIT_S", 0.3)
    study = Study(tmp_path, monkeypatch, agent, Judge(tmp_path, "yes"))
    written = asyncio.run(study.analyse_and_write())
    first = S.FILE if outcome == "picture" else setup_flow.FILE
    other = setup_flow.FILE if outcome == "picture" else S.FILE
    assert f"- Figure 1: figures/{setup_flow.FILE} — the study's set-up" in study.asked[0] and f"- Figure 2: figures/{RESULT}" in study.asked[0]
    assert _numbers(study.root) == {first: 1, RESULT: 2}
    assert written.count("![**Figure 1.**") == 1 and f"](figures/{first})" in written and "![**Figure 2.** Pull needed." in written
    assert (study.root / "figures" / first).is_file() and not (study.root / "figures" / other).exists()
    assert S.hindrance(study.eng.config, study.root, [RESULT]) == "", "the chart is there, wherever it is shown"
    assert other not in written
    line = S.quality_line(study.root)
    assert (line is None) if outcome == "picture" else ("Figure 1 is a chart of the set-up" in str(line))
    assert study.tried_beside == [False], "no picture is made while FI times the delivered code"
    assert stopped == (["agent"] if outcome == "late" else [])
    study.eng._supplement_always({**RUN, "quest_root": str(study.root)}, study.root / "paper" / "paper.md", None)  # as the delivery does
    more = study.root / "paper" / "supplement.md"
    said = more.read_text(encoding="utf-8") if more.is_file() else ""
    assert ("## The set-up of the study" in said) is (outcome == "picture"), "the chart is in the paper or in its supplement"
    assert (study.root / "paper" / setup_flow.FILE).is_file() is (outcome == "picture")


def test_the_quality_report_says_in_one_plain_row_why_there_is_no_picture(tmp_path: Path, final: Any, monkeypatch: Any) -> None:
    from core import quality_report

    study = Study(tmp_path, monkeypatch, None, Judge(tmp_path))
    asyncio.run(study.analyse_and_write())
    rows = [r for r in quality_report._paper_problems(quality_report._Quest(study.root)) if "Figure 1 is a chart" in r["text"]]
    assert [r["status"] for r in rows] == ["disclosed"] and "`claude` command-line tool" in rows[0]["text"]
    assert "Figure 1 is a chart of the set-up: a picture" in quality_report.render(quality_report.build(study.root, running=False))


def test_the_analysis_does_not_wait_for_the_picture(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    stopped: list[str] = []
    study = Study(tmp_path, monkeypatch, _hangs(stopped), Judge(tmp_path))

    async def main() -> None:
        await study.eng._node_analyze(dict(RUN))
        assert study.drawing()
        ran: list[bool] = []

        async def step(state: Any) -> dict[str, Any]:
            ran.append(study.drawing())
            return {}

        await study.eng._audited("cross_check", step)({})
        assert ran == [True] and stopped == []
        await study.eng._audited("design", step)({})                         # the picture rests on the plan this step makes
        assert ran == [True, False] and stopped == ["agent"]

    asyncio.run(main())
    record = _kept(study.root)
    assert not record["done"] and _nodes(record) == {S.NODE: 1, S.READ_NODE: NOTE_CALLS}, "the next analysis goes on with it"


class Planned(Study):
    """A study whose plan is settled and not frozen yet: nothing was written or run."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: Any, judge: Any) -> None:
        super().__init__(tmp_path, monkeypatch, agent, judge)
        self.frozen = setup_flow._protocol_file(self.root)
        self.kept, self.beside, self.given = self.frozen.read_bytes(), [], []
        self.frozen.unlink()
        self.text, self.more = FACTS, "- F = m a  (the law of motion)"
        monkeypatch.setattr(S, "texts_of", lambda root, protocol=None: self.given.append(protocol) or {"facts": self.text, "more": self.more})
        self.eng._draft_protocol = lambda state: {"the plan's": "own"}

    def freeze(self) -> None:
        self.frozen.write_bytes(self.kept)

    async def step(self, name: str) -> None:
        async def ran(state: Any) -> dict[str, Any]:
            await asyncio.sleep(0.05)
            self.beside.append((name, self.drawing()))
            return {}
        await self.eng._audited(name, ran)(dict(RUN))


def test_the_picture_starts_when_the_plan_is_settled_and_is_ready_before_the_analysis(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = Agent(scene())
    study = Planned(tmp_path, monkeypatch, agent, Judge(tmp_path, "yes"))

    async def main() -> str:
        await study.step("implement")
        assert study.given == [{"the plan's": "own"}], "made from the plan as it is before the freeze"
        while study.drawing():
            await asyncio.sleep(0.02)
        assert _kept(study.root)["drawn"]
        study.freeze()
        await study.eng._start_picture(dict(RUN), planned=True)              # the run step, once the plan is frozen
        assert study.given[-1] is None
        return await study.analyse_and_write()

    written = asyncio.run(main())
    assert len(agent.prompts) == 1 and f"](figures/{S.FILE})" in written and S.quality_line(study.root) is None
    assert S.shown(study.root) == S.FILE, "its record names the frozen plan"


def test_a_picture_goes_on_beside_the_steps_up_to_the_writing_while_its_text_is_the_same(
        tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    stopped: list[str] = []
    agent = _hangs(stopped)
    study = Planned(tmp_path, monkeypatch, agent, Judge(tmp_path))

    async def begun(n: int) -> None:                                         # on a busy computer a step can end before the agent starts
        while agent.begun < n:
            await asyncio.sleep(0.02)

    async def main() -> None:
        await study.step("implement_outline")
        await begun(1)
        first = study.eng.__dict__["_picture_task"]
        for name in ("implement", "execute", "execute_reflect", "improve", "evidence_gate", "cross_check"):
            await study.step(name)
        study.freeze()
        study.more = "- F = m a  (Newton's second law)"                      # reworded while the plan was checked
        await study.eng._node_analyze(dict(RUN))
        assert study.eng.__dict__["_picture_task"] is first and stopped == []
        study.text = FACTS + " It is made of wood."
        await study.step("implement")                                       # the plan was changed: made anew from its new text
        assert stopped == ["agent"] and study.eng.__dict__["_picture_task"] is not first
        await begun(2)
        await study.step("design")
        assert stopped == ["agent", "agent"] and not study.drawing(), "the step that makes the plan: what it rests on goes"

    asyncio.run(main())
    assert all(drew for name, drew in study.beside if name != "design") and study.beside[-1] == ("design", False)


def test_a_picture_finished_while_the_plan_is_frozen_names_the_frozen_plan(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    gate = asyncio.Event()

    class Slow(Agent):
        async def run(self, prompt: str, **kw: Any) -> RunnerOutput:
            await gate.wait()
            return await super().run(prompt, **kw)

    study = Planned(tmp_path, monkeypatch, Slow(scene()), Judge(tmp_path, "yes"))

    async def main() -> None:
        await study.step("implement")
        study.freeze()
        gate.set()
        while study.drawing():
            await asyncio.sleep(0.02)

    asyncio.run(main())
    assert S.shown(study.root) == S.FILE


def test_nothing_is_started_early_without_the_key_or_for_one_step_alone(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    study = Planned(tmp_path, monkeypatch, Agent(), Judge(tmp_path))
    study.eng._step = lambda: object()
    asyncio.run(study.step("implement"))
    study.eng._step = lambda: None
    study.eng.config.output.system_schematic = False
    asyncio.run(study.step("implement"))
    assert study.beside == [("implement", False)] * 2 and study.given == [] and not (study.root / ".fi" / S.RECORD).exists()


@pytest.mark.parametrize("name", ["analysis", "paper"])
def test_a_study_run_one_step_at_a_time_starts_nothing_and_says_so(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """It was started at the analysis, waited for, cut off, and never shown: the next step is another start of FI."""
    from core import quality_report
    from core.config import StepConfig

    agent, judge, said = Agent(scene()), Judge(tmp_path, "yes"), []
    study = Study(tmp_path, monkeypatch, agent, judge)
    study.eng.config.step = StepConfig(name=name, after=tmp_path)
    monkeypatch.setattr(study.eng, "_progress", lambda text, *a, **k: said.append(text))

    async def main() -> None:
        if name == "analysis":
            await study.eng._node_analyze(dict(RUN))
        else:
            setup_flow.draw(study.root, [RESULT])
            await study.eng._node_write(dict(RUN))
        assert not study.drawing() and "_picture_task" not in study.eng.__dict__
        await study.eng._finish_picture()

    asyncio.run(main())
    assert agent.prompts == [] and judge.calls == 0 and not any("icture" in text for text in said) and _numbers(study.root) == {setup_flow.FILE: 1, RESULT: 2}
    rows = [r["text"] for r in quality_report._paper_problems(quality_report._Quest(study.root)) if "Figure 1 is a chart" in r["text"]]
    assert len(rows) == 1 and "run one step at a time" in rows[0]


def test_a_plan_whose_text_cannot_be_read_yet_stops_no_step(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    study = Planned(tmp_path, monkeypatch, Agent(), Judge(tmp_path))
    monkeypatch.setattr(S, "texts_of", lambda *a: (_ for _ in ()).throw(KeyError("protocol")))
    asyncio.run(study.step("implement"))
    assert study.beside == [("implement", False)] and not (study.root / ".fi" / S.RECORD).exists()


def test_a_usage_limit_of_the_reading_ends_the_picture_and_not_the_study(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    study = Study(tmp_path, monkeypatch, Agent(scene()), None)

    class Limited:
        async def chat(self, messages: Any, **kw: Any) -> str:
            if str(kw.get("node")).startswith(S.NODE):
                raise ProviderLimitError(LIMIT_SAID, provider="claude_cli", model="m")
            return "{}"

    async def client_for(node: Any) -> Any:
        return Limited(), False

    study.eng._client = Limited()
    study.eng._client_for = client_for

    async def main() -> str:
        await study.eng._audited("analyze", study.eng._node_analyze)(dict(RUN))
        patch = await study.eng._audited("write", study.eng._node_write)(dict(RUN))
        return Path(patch["paper_md"]).read_text(encoding="utf-8")

    written = asyncio.run(main())
    assert f"](figures/{setup_flow.FILE})" in written and _kept(study.root)["why"] == S.LIMIT
    assert "_provider_unavailable" not in study.eng.__dict__


def test_a_study_taken_up_again_at_the_write_step_still_gets_its_picture_but_a_rewrite_does_not_ask_again(
        tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = Agent(scene())
    study = Study(tmp_path, monkeypatch, agent, Judge(tmp_path, "yes"))
    setup_flow.draw(study.root, [RESULT])
    asyncio.run(study.eng._node_write(dict(RUN)))
    assert S.shown(study.root) == S.FILE and len(agent.prompts) == 1
    (study.root / "figures" / S.FILE).unlink()
    S._flow._write_record(study.root, {**_kept(study.root), "drawn": False, "retry": True, "why": S.LATE}, S.RECORD)
    asyncio.run(study.eng._node_write(dict(RUN)))
    assert len(agent.prompts) == 1 and _numbers(study.root) == {setup_flow.FILE: 1, RESULT: 2}
    assert not (study.root / "figures" / S.FILE).exists() and (study.root / "figures" / setup_flow.FILE).is_file()


def test_a_study_taken_up_at_the_write_step_draws_anew_when_what_the_picture_rests_on_has_changed(
        tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The plan's prose was changed while its frozen protocol stayed as it was: the accepted picture of the old text was kept."""
    agent = Agent(scene(), scene("# 2\n"))
    study = Study(tmp_path, monkeypatch, agent, Judge(tmp_path, "yes", "yes"))
    asyncio.run(study.analyse_and_write())
    first = _kept(study.root)
    asyncio.run(study.eng._node_write(dict(RUN)))
    assert len(agent.prompts) == 1 and _kept(study.root)["key"] == first["key"], "nothing changed: no call"
    for name in ("_picture_task", "_picture_of"):                            # another start of FI
        study.eng.__dict__.pop(name, None)
    monkeypatch.setattr(S, "texts_of", lambda *a: TEXTS | {"facts": FACTS + " It is made of wood."})
    asyncio.run(study.eng._node_write(dict(RUN)))
    assert len(agent.prompts) == 2 and _kept(study.root)["key"] != first["key"] and _numbers(study.root) == {S.FILE: 1, RESULT: 2}
    study.eng.config.output.paper_format = "ieee_access"                     # a paper that has no room for it
    asyncio.run(study.eng._node_write(dict(RUN)))
    assert len(agent.prompts) == 2 and _numbers(study.root) == {setup_flow.FILE: 1, RESULT: 2}
    monkeypatch.setattr(S, "texts_of", lambda *a: (_ for _ in ()).throw(KeyError("protocol")))
    asyncio.run(study.eng._node_write(dict(RUN)))                            # what cannot be read stops no study


def test_a_commissioned_study_keeps_the_time_its_paper_needs(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    stopped: list[str] = []
    study = Study(tmp_path, monkeypatch, _hangs(stopped), Judge(tmp_path))
    study.eng._study_left_s = lambda: 590.0                                  # less than the writing needs
    began = time.monotonic()
    asyncio.run(study.analyse_and_write())
    assert stopped == ["agent"] and time.monotonic() - began < 60 and _kept(study.root)["why"] == S.LATE


def test_with_the_key_off_nothing_is_started_and_an_earlier_picture_goes(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = Agent(scene())
    study = Study(tmp_path, monkeypatch, agent, Judge(tmp_path, "yes"))
    study.eng.config.output.system_schematic = False
    asyncio.run(study.analyse_and_write())
    assert agent.prompts == [] and not (study.root / ".fi" / S.RECORD).exists() and _numbers(study.root) == {setup_flow.FILE: 1, RESULT: 2}
    study.eng.config.output.system_schematic = True
    asyncio.run(study.analyse_and_write())
    assert _numbers(study.root) == {S.FILE: 1, RESULT: 2}
    study.eng.config.output.system_schematic = False
    asyncio.run(study.analyse_and_write())
    assert _numbers(study.root) == {setup_flow.FILE: 1, RESULT: 2} and not (study.root / "figures" / S.FILE).exists()


def test_a_study_taken_up_at_the_write_step_with_the_key_off_shows_no_earlier_picture(
        tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    study = Study(tmp_path, monkeypatch, Agent(scene()), Judge(tmp_path, "yes"))
    asyncio.run(study.analyse_and_write())
    assert _numbers(study.root) == {S.FILE: 1, RESULT: 2}
    study.eng.config.output.system_schematic = False
    asyncio.run(study.eng._node_write(dict(RUN)))
    assert _numbers(study.root) == {setup_flow.FILE: 1, RESULT: 2} and not (study.root / ".fi" / S.RECORD).exists()


def test_a_cancelled_study_leaves_no_program_of_the_picture(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real runner with a stand-in program that starts another one: both are gone once the picture is stopped."""
    import sys

    beat = (tmp_path / "beat.txt").as_posix()
    child = f"import time\nwhile True:\n    open(r'{beat}', 'w').write(str(time.time()))\n    time.sleep(0.1)\n"
    program = tmp_path / "stand_in.py"
    program.write_text(f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {child!r}])\ntime.sleep(300)\n", encoding="utf-8")
    runner = S.Runner(mode="host", launcher=[sys.executable, str(program)])
    study = Study(tmp_path, monkeypatch, runner, Judge(tmp_path))

    async def main() -> None:
        await study.eng._node_analyze(dict(RUN))
        while not Path(beat).exists():
            await asyncio.sleep(0.05)
        await study.eng._stop_picture()

    asyncio.run(asyncio.wait_for(main(), 120))
    assert runner.asked, "the id of the conversation is known although the round never ended"
    time.sleep(0.5)
    last = Path(beat).read_text()
    time.sleep(1)
    assert Path(beat).read_text() == last


def test_the_checks_of_the_runs_figures_never_count_the_picture(tmp_path: Path, final: Any) -> None:
    root = _quest(tmp_path)
    _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    S.place_quietly(root)
    setup_flow.place_quietly(root)
    assert setup_flow.figures(root) == [S.FILE] and setup_flow.without(root, [RESULT, S.FILE]) == [RESULT]
    assert setup_flow.without(root, [setup_flow.FILE]) == [setup_flow.FILE], "FI put no such file there now"
    assert setup_flow.caption_for(root, S.FILE).startswith("A cart carries three crates")


def test_a_copy_into_figures_that_fails_leaves_the_chart(tmp_path: Path, final: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _quest(tmp_path)
    _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    with monkeypatch.context() as m:
        m.setattr(setup_flow.shutil, "copyfile", lambda *a, **k: (_ for _ in ()).throw(PermissionError("read only")))
        S.place_quietly(root)
    setup_flow.place_quietly(root)
    assert _numbers(root) == {setup_flow.FILE: 1, RESULT: 2} and (root / "figures" / setup_flow.FILE).is_file()
    assert "FI could not put it in figures/" in str(S.quality_line(root))


@pytest.mark.parametrize("then", ["changed", "gone", "not recorded"])
def test_the_paper_takes_only_the_pdf_that_was_accepted(tmp_path: Path, final: Any, then: str) -> None:
    """The folder of the rounds is open to the agent that writes the code: a PDF put there went into the paper, and so did a copy
    from before when that folder had none any more."""
    root, paper = _quest(tmp_path), tmp_path / "quest" / "figures" / "paper" / "setup_schematic.pdf"
    made = _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    pdf = root / ".fi" / S.WORK / "round1" / "figure.pdf"
    accepted = pdf.read_bytes()
    S.place_quietly(root)
    assert paper.read_bytes() == accepted
    paper.write_bytes(b"%PDF-1.4 another picture")
    S.place_quietly(root)
    assert paper.read_bytes() == accepted, "a changed copy is made again"
    if then == "changed":
        pdf.write_bytes(b"%PDF-1.4 another picture")
    elif then == "gone":
        pdf.unlink()
    else:
        S._flow._write_record(root, {k: v for k, v in made.items() if k != "pdf_sha256"}, S.RECORD)
    S.place_quietly(root)
    assert not paper.exists() and S.shown(root) == S.FILE and S.quality_line(root) is None


def test_the_papers_pdf_takes_the_picture_at_the_size_it_was_drawn(tmp_path: Path, final: Any) -> None:
    """Its words are 8 pt at that size: a third of the page high, as other figures are set, they would be 5.7 pt."""
    from generation._paper_figures import prefer_paper_figures

    root, line = _quest(tmp_path), f"![Cart.](figures/{S.FILE})\n"
    _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    S.place_quietly(root)
    assert prefer_paper_figures(line, root) == ("![Cart.](figures/paper/setup_schematic.pdf){width=100% height=47%}\n", 1)
    asyncio.run(S.draw_quietly(root, on=False))
    assert not (root / "figures" / "paper" / "setup_schematic.pdf").exists()


def test_the_supplement_shows_the_chart_only_when_a_picture_took_its_place(tmp_path: Path, final: Any) -> None:
    from core import supplement

    root = _quest(tmp_path)
    assert supplement.setup_chart(root) == "" and not supplement.anything(root)
    _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    assert supplement.anything(root)
    assert supplement.write(root, None, {supplement.SETUP: supplement.setup_chart(root)})
    said = (root / "paper" / "supplement.md").read_text(encoding="utf-8")
    assert f"![The set-up of the study]({setup_flow.FILE})" in said and setup_flow.caption(root) in said
    assert "The paper keeps its chart of the set-up here" in said
    assert (root / "paper" / setup_flow.FILE).read_bytes() == (root / ".fi" / setup_flow.FILE).read_bytes()
    asyncio.run(S.draw_quietly(root, on=False))
    assert not supplement.write(root, None, {supplement.SETUP: supplement.setup_chart(root)})
    assert not (root / "paper" / setup_flow.FILE).exists()


def test_poster_and_slides_take_the_picture_with_the_papers_number(tmp_path: Path, final: Any) -> None:
    from core.engine import _place_figures
    from generation._paper_figures import paper_figure_set

    root = _quest(tmp_path)
    _draw(root, Agent(scene()), Judge(tmp_path, "yes"))
    S.place_quietly(root)
    setup_flow.place_quietly(root)
    paper, placed, _ = _place_figures(DRAFT, STATE, root=root)  # type: ignore[arg-type]
    assert placed == [S.FILE, RESULT]
    lines = paper.split("\n")
    at = next(i for i, line in enumerate(lines) if f"figures/{S.FILE}" in line)
    assert lines.index("## Method") < at < lines.index("## Results")
    files = sorted(p.name for p in (root / "figures").iterdir())
    shown, numbers = paper_figure_set(paper, files, dict(STATE), root)
    assert S.FILE in shown and numbers[S.FILE] == 1 and setup_flow.FILE not in shown
