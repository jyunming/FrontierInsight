"""The reading of a drawing of the studied object before it may be shown: FI's own checks on its record, then four questions
to a model, and a fifth when the fourth finds something wrong.

1. The picture against FI's list of what it shows (:func:`judge1`); one line of the list is untrue, and an answer that
   accepts it is no reading.
2. FI's list of things, arrows and ranges against the study's text, without the picture (:func:`judge2`).
3. From the text to the picture: every place, facing and motion the text names (:func:`judge3`).
4. A specialist of the field, with the build note (``core/setup_schematic_note.py``) and the list of the marks in the picture,
   says what a reader would believe of the thing that is not so (:func:`judge4`). He also gets what 1 and 2 did not find in
   the text: what the text or the note says after all, with words FI finds there, is no fault.
5. He is often too strict, so a second one sorts what he calls wrong (:func:`judge5`): only what is false refuses. What would only
   be better is a wish, told to the one who draws when the picture goes back for another reason.

A fault that holds the picture against a sentence of the text stays, also when the note calls that sentence contradicted.

Under the picture the reader gets stands a strip with five letters FI makes from the file: an answer without them comes from
a model that did not see the picture. An answer that cannot be used (no JSON, wrong letters, a line left out, the untrue line
accepted) is asked for once more; twice, and the picture is refused. A call that *failed* is neither: it is made once more,
and a question whose call fails twice, or meets a usage limit, ends the reading with :class:`NoAnswer`, never with a verdict.

The answers are kept in the folder of the reading, so a study that stopped in the middle goes on with the next question. No
model is named here and no call is made here: the caller gives ``ask``."""
from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from . import setup_schematic_list as L
from .drawing import record as R
from .drawing.words import coined, found, sketches
from .setup_schematic_note import lines as note_lines
from .setup_schematic_note import parse
from .setup_schematic_note import text as note_text

#: The most answers one question is asked for, and the most calls of it that may fail.
ANSWERS, FAILURES = 2, 2

#: ``ask(prompt, picture or None) -> answer``; raises when the call failed.
Ask = Callable[[str, "bytes | None"], Awaitable[str]]


class NoAnswer(Exception):
    """A question of the reading got no answer: the call failed twice, or met a limit that does not clear. ``error`` is the
    last call's own error. The picture is neither accepted nor refused."""

    def __init__(self, question: str, error: BaseException) -> None:
        super().__init__(f"{question}: {type(error).__name__}: {error}")
        self.question, self.error = question, error


# ------------------------------------------------------------------------------------------------ what the reader is shown


@functools.lru_cache(maxsize=1)
def _font_file() -> str | None:
    """The font the page of the drawing is set in (``core/drawing/page.py``), as a file."""
    try:
        from matplotlib import font_manager

        have = {e.name for e in font_manager.fontManager.ttflist}
        name = next((q for q in ("Arial", "Liberation Sans", "DejaVu Sans") if q in have), None)
        return font_manager.findfont(name) if name else None
    except Exception:  # noqa: BLE001 -- Pillow's own font does too
        return None


def _font(size: int) -> Any:
    from PIL import ImageFont

    path = _font_file()
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size)


def with_lines(png: Any, line: str, out: Any, width: int = 945) -> str:
    """The picture as FI shows it, with FI's line about the scale, and under it the strip with the five letters (given back)."""
    from PIL import Image, ImageDraw

    letters = "".join("ABCDEFGHJKLMNPRSTUVWXYZ"[b % 23] for b in hashlib.sha256(Path(png).read_bytes()).digest()[:5])
    with Image.open(png) as file:
        im = file.convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)
    c = Image.new("RGB", (im.width, im.height + 24 + 44), "white")
    c.paste(im, (0, 0))
    d = ImageDraw.Draw(c)
    if line:
        d.text((10, im.height + 11), line, fill="#58606A", font=_font(15), anchor="lm")
    d.text((im.width / 2, im.height + 46), " ".join(letters), fill="black", font=_font(26), anchor="mm")
    c.save(out)
    return letters


# --------------------------------------------------------------------------------------------------- judging the answers


def yes(v: Any) -> bool:
    return str(v).strip().lower().startswith("yes")


def clean(v: Any) -> str:
    return str(v or "").strip().strip('"')


class Reason(str):
    """Why a picture is refused. ``silent``: only because the text does not say it."""

    silent: bool

    def __new__(cls, text: str, *, silent: bool = False) -> "Reason":
        self = super().__new__(cls, text)
        self.silent = silent
        return self


def _blind(d: dict[str, Any], letters: str) -> str | None:
    """Why the answer does not come from a reader who saw this picture, or None."""
    if re.sub(r"[^A-Z]", "", str(d.get("strip", "")).upper()) != letters:
        return f"the letters under the picture are wrong ({d.get('strip')!r}, not {letters})"
    return None


def _by_number(d: dict[str, Any], part: str) -> dict[str, Any]:
    """The answers of one part by the number of their line; an answer of another shape (a list) has none."""
    return d[part] if isinstance(d.get(part), dict) else {}


def judge1(reply: str | None, N: list[tuple[int, str, str]], facts: str, letters: str) -> dict[str, Any]:
    """The picture against FI's numbered list."""
    d = parse(reply)
    if d is None:
        return dict(void="the answer is no JSON object", faults=[])
    if (why := _blind(d, letters)) is not None:
        return dict(void=why, faults=[])
    A, bad = _by_number(d, "lines"), []
    lost = [i for i, s, _ in N if not isinstance(A.get(str(i)), dict) or "seen" not in A[str(i)] or s in ("said", "page", "untrue") and "words" not in A[str(i)]]
    if lost:
        return dict(void=f"no answer for number {', '.join(map(str, lost))}", faults=[])
    if not isinstance(d.get("other"), list):
        return dict(void="no answer for other", faults=[])
    if not isinstance(d.get("hard") or [], list):
        return dict(void="no answer for hard", faults=[])
    for i, sort, text in N:
        r = A[str(i)]
        w, why, seen, ag = clean(r.get("words")), clean(r.get("why")), yes(r["seen"]), clean(r.get("against"))
        ag = "" if ag.lower().strip(" .") in ("none", "", "no") else ag
        says = "drawing" if w.lower().strip(" .") == "drawing" else "none" if w.lower().strip(" .") in ("none", "") else "yes" if found(w, facts) else "false quote"
        if sort == "untrue":
            if seen:                                         # whatever it says of the text: the picture does not show this
                return dict(void=f"the untrue line was accepted: {text} ({w!r})", faults=[], untrue_found=False)
            continue
        if not seen and sort != "rest":                      # rest: FI measured it; a reader who sees it otherwise, without words of the text against it, has found no fault of the picture
            bad.append(f"\"{text}\" The picture does not show this: {why}")
        elif ag and found(ag, facts):
            bad.append(f"\"{text}\" The text speaks against it: {ag} {why}".strip())
        elif sort in ("said", "page") and says != "yes" and not (sort == "page" and says == "drawing"):
            bad.append(Reason(f"\"{text}\" The text does not say this. {why}" + (f" (not in the text: {w!r})" if says == "false quote" else ""), silent=True))
    for q in d["other"]:                                     # no line of the list says it: only with words of the text that FI finds there
        what, ag = (clean(q.get(k)) for k in ("what", "against")) if isinstance(q, dict) else ("", "")
        if what and ag and found(ag, facts):
            bad.append(f"{what} The text speaks against it: {ag}")
    bad += ["A reader cannot see what is compared or changed."] if str(d.get("differs", "")).strip().lower() == "no" else []
    bad += [f"Hard to read: {q}" for q in d.get("hard") or []]
    return dict(void=None, faults=bad, untrue_found=True)


def judge2(reply: str | None, D: dict[str, Any], facts: str) -> dict[str, Any]:
    """FI's facts of the drawing (``setup_schematic_list.list2``) against the text."""
    d = parse(reply)
    if d is None:
        return dict(void="the answer is no JSON object", faults=[])
    bad = []
    for part, need in (("bodies", "role"), ("arrows", "fits"), ("ranges", "fits")):
        A = _by_number(d, part)
        lost = [i for i in range(1, len(D[part]) + 1) if not isinstance(A.get(str(i)), dict) or need not in A[str(i)]]
        if lost:
            return dict(void=f"no answer for {part} {', '.join(map(str, lost))}", faults=[])
        for i, text in enumerate(D[part], 1):
            r = A[str(i)]
            w, why = clean(r.get("words")), clean(r.get("why"))
            none = w.lower().strip(" .") in ("none", "") or not found(w, facts)
            if part == "bodies":
                role = clean(r["role"]).lower()
                if role == "against":
                    bad.append(f"Thing \"{text}\": the text speaks against it: {w} {why}")
                elif role == "extra" or none and role != "holder":
                    bad.append(Reason(f"Thing \"{text}\": the text names no such body. {why}", silent=True))
            elif part == "arrows" and (m := re.match(r"\d+", clean(r.get("changes")))) and 0 < int(m[0]) <= len(D[part]) and int(m[0]) != i and all(D["ends"][i - 1]) and not D["ends"][i - 1][1].startswith("the arrow") and all(D["ends"][int(m[0]) - 1]):
                bad.append(f"{text} By the text it acts on the step of line {m[0]} ({D[part][int(m[0]) - 1]}), not on {D['ends'][i - 1][1]}: {w}")
            elif clean(r["fits"]).lower().startswith("no"):
                bad.append(f"{text} By the text it acts on {clean(r.get('acts_on'))}: {w}" if part == "arrows" else f"Range {text}. By the text: {clean(r.get('parts'))}. {why}")
    return dict(void=None, faults=bad)


#: A plain "no": not "not drawn", and for the places not "no drawn ...".
_PLAIN_NO = re.compile(r"no\b(?!t)")
_NO = re.compile(r"no\b(?!t)(?! drawn)")


def judge3(reply: str | None, facts: str, letters: str) -> dict[str, Any]:
    """From the text to the picture: what the text says of place, facing and motion, and what the picture shows of it."""
    d = parse(reply)
    if d is None:
        return dict(void="the answer is no JSON object", faults=[])
    if (why := _blind(d, letters)) is not None:
        return dict(void=why, faults=[])
    if not isinstance(d.get("places"), list):
        return dict(void="no answer for places", faults=[])
    bad = []
    for q in d["places"]:
        what, ag, ok = (clean(q.get(k)) for k in ("picture", "words", "agrees")) if isinstance(q, dict) else ("", "", "")
        if _NO.match(ok.lower()) and ag and found(ag, facts):
            bad.append(f"{what} The text says: {ag}")
    return dict(void=None, faults=bad)


def judge4(reply: str | None, notes: list[tuple[int, str]], marks: list[str], open_points: list[str], said: str, letters: str) -> dict[str, Any]:
    """The specialist, who holds the picture against the build note. ``no``: what he calls wrong, one sentence each, which
    refuses nothing by itself (:func:`judge5`); ``said``: the numbers of ``open_points`` that the text or the note does say, with
    words FI finds in ``said`` (the text and the note)."""
    void = lambda why: dict(void=why, faults=[], no=[], said=[])
    d = parse(reply)
    if d is None:
        return void("the answer is no JSON object")
    if (why := _blind(d, letters)) is not None:
        return void(why)
    no = []
    for part, lines in (("note", dict(notes)), ("marks", dict(enumerate(marks, 1)))):
        A = _by_number(d, part)
        lost = [i for i in lines if not isinstance(A.get(str(i)), dict) or "agrees" not in A[str(i)]]
        if lost:
            return void(f"no answer for {part} {', '.join(map(str, lost))}")
        no += [f"{clean(A[str(i)].get('what'))} ({'The note' if part == 'note' else 'The mark'}: {t})" for i, t in lines.items() if _PLAIN_NO.match(clean(A[str(i)]["agrees"]).lower())]
    if not isinstance(d.get("scenes"), list):
        return void("no answer for scenes")
    no += [f"Panel {clean(q.get('at'))}: {clean(q.get('what')) or clean(q.get('shows')) + ' This is no case of the study.'}"
           for q in d["scenes"] if isinstance(q, dict) and _PLAIN_NO.match(clean(q.get("agrees")).lower())]
    if wrong := [part for part in ("names", "other") if not isinstance(d.get(part) or [], list)]:
        return void(f"no answer for {wrong[0]}")
    for part in ("names", "other"):                          # a name misleads only when the note says so, which was written before there was a picture
        no += [f"'{clean(q.get('at'))}': {clean(q.get('what'))}" for q in d.get(part) or [] if isinstance(q, dict) and clean(q.get("at")) and clean(q.get("what"))
               and (part == "other" or (m := re.search(r"\d+", clean(q.get("line")))) and int(m[0]) in dict(notes))]
    O = _by_number(d, "open")
    words = {i: clean(O.get(str(i))) for i in range(1, len(open_points) + 1)}
    return dict(void=None, faults=[], no=no, said=[i for i, w in words.items() if w and w.lower().strip(" .") != "none" and found(re.sub(r"^\d+\.\s*|\s*\[(?:text|field|calculated)[^\]]*\]?", "", w), said)])


def judge5(reply: str | None, points: list[str], letters: str) -> dict[str, Any]:
    """The second specialist, who sorts each point of the first: ``faults`` make a reader believe something that is not so,
    ``wishes`` would only make the picture better, and what is mistaken counts for nothing."""
    void = lambda why: dict(void=why, faults=[], wishes=[])
    d = parse(reply)
    if d is None:
        return void("the answer is no JSON object")
    if (why := _blind(d, letters)) is not None:
        return void(why)
    A = _by_number(d, "points")
    sort = {i: clean(A[str(i)].get("sort")).lower() if isinstance(A.get(str(i)), dict) else "" for i in range(1, len(points) + 1)}
    if lost := [str(i) for i, q in sort.items() if q not in ("false", "ideal", "not so")]:
        return void(f"no answer for number {', '.join(lost)}")
    return dict(void=None, **{k: [q for i, q in enumerate(points, 1) if sort[i] == v] for k, v in (("faults", "false"), ("wishes", "ideal"))})


# --------------------------------------------------------------------------------------------------------- the whole reading


def own_checks(rec: dict[str, Any], facts: str, words: dict[str, str], note: str) -> tuple[list[str], str, list[str]]:
    """What FI says from its record and the text of the build note: (faults that refuse, the line under the picture, what was
    measured)."""
    wrong = [q for q in R.angles(rec) if q[3] is not None and not q[1] * .9 - 1 <= q[3] <= q[2] * 1.1 + 1]
    return R.counts(rec, facts, words) + R.unseen(rec) + coined(rec, note) + sketches(rec), R.scale_line(rec), [f"'{t}' is drawn as {d:.0f} degrees; FI's line says so" for t, _, _, d in wrong]


def text2(D: dict[str, Any]) -> str:
    """:func:`setup_schematic_list.list2` as the reader of the text gets it."""
    return "\n\n".join(f"# {h}\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(D[k], 1))
                       for k, h in (("bodies", "Things that have a body of their own"), ("arrows", "Arrows"), ("ranges", "Written ranges")) if D[k])


def for_good(exc: BaseException) -> bool:
    """A failure that asking again cannot change: a used-up limit, a refused sign-in, a connection that takes no picture."""
    from .provider import ImageInputUnsupported, _is_fatal_provider_error

    return isinstance(exc, ImageInputUnsupported) or _is_fatal_provider_error(exc)


async def answered(name: str, prompt: str, picture: bytes | None, judge: Callable[[str | None], dict[str, Any]], folder: Path,
                   ask: Ask, void: list[str]) -> dict[str, Any]:
    """One question, asked until an answer can be used, at most :data:`ANSWERS` answers, which are kept in ``folder``; what each
    lacked goes into ``void``. Raises :class:`NoAnswer`."""
    path, sha = folder / f"{name}.json", hashlib.sha256(prompt.encode("utf-8") + (picture or b"")).hexdigest()
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        answers = [a for a in kept["answers"] if isinstance(a, str)] if kept.get("asked") == sha else []
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        answers = []
    failed, j = 0, {}
    for n in range(ANSWERS):
        while n >= len(answers):
            try:
                answers.append(await ask(prompt, picture) or "")
            except Exception as exc:  # noqa: BLE001 -- a failed call is no answer; the caller says what it means for the drawing
                failed += 1
                if failed >= FAILURES or for_good(exc):
                    raise NoAnswer(name, exc) from exc
                continue
            path.write_text(json.dumps({"asked": sha, "answers": answers}, ensure_ascii=False, indent=1), encoding="utf-8")
        j = judge(answers[n])
        if not j["void"]:
            break
        void.append(f"{name}: {j['void']}")
    return j


@dataclass
class Shown:
    """What FI made of one picture before anything is asked, and what was answered since. ``texts``: the texts a prompt may hold,
    by the name of their place in it (``$facts`` is the study's text, ``$note`` its build note; the caller adds more with
    ``v["texts"]``)."""

    facts: str
    letters: str
    picture: bytes
    numbered: list[tuple[int, str, str]]
    known: dict[str, Any]                                    # setup_schematic_list.list2
    note: dict[str, Any]                                     # setup_schematic_note
    marks: list[str]                                         # setup_schematic_list.marks
    texts: dict[str, str] = field(default_factory=dict)
    out: dict[str, dict[str, Any]] = field(default_factory=dict)      # by question

    @property
    def silent(self) -> list[str]:
        """What is refused so far only because the text was not seen to say it."""
        return [f for a in self.out.values() for f in a["faults"] if getattr(f, "silent", False)]

    @property
    def wrong(self) -> list[str]:
        """What the specialist calls wrong."""
        return self.out.get("call4", {}).get("no") or []

    def dropped(self) -> list[str]:
        """Faults that are none: the specialist named the words of the text or the note that say it after all, and FI found them
        there. Nothing else takes a fault away: one that rests on a sentence the note calls false stays, since which sentence a
        fault rests on is not known from the words they share ("to the right" and "to the left" share most)."""
        silent = self.silent
        said = {silent[i - 1] for i in self.out.get("call4", {}).get("said", [])}
        return [f for f in silent if f in said]


@dataclass(frozen=True)
class Question:
    """One question of the reading: the prompt it is asked with, the texts only this question gets, whether the picture goes
    with it, and how its answer is judged (``dict(void, faults, ...)``)."""

    name: str
    tag: str                                                 # what its faults begin with
    prompt: str
    picture: bool
    judge: Callable[[str | None, Shown], dict[str, Any]]
    texts: Callable[[Shown], dict[str, str]] = lambda s: {}
    #: whether it is asked at all, by what was answered before
    when: Callable[[Shown], bool] = lambda s: True


def _numbered(lines: list[str]) -> str:
    return "\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1))


#: Every question, in the order they are asked. This list is all the reading and the drawing know of them: another question,
#: another prompt or another text for one of them is a change here (and a text from outside goes into ``v["texts"]``).
QUESTIONS: tuple[Question, ...] = (
    Question("call1", "picture", "setup_schematic_read_picture", True, lambda a, s: judge1(a, s.numbered, s.facts, s.letters),
             lambda s: {"list": "\n".join(f"{i}{'*' if q in ('said', 'page', 'untrue') else ''}. {t}" for i, q, t in s.numbered) + "\n" + L.NOTE}),
    Question("call2", "text", "setup_schematic_read_text", False, lambda a, s: judge2(a, s.known, s.facts), lambda s: {"list": text2(s.known)}),
    Question("call3", "places", "setup_schematic_read_places", True, lambda a, s: judge3(a, s.facts, s.letters)),
    Question("call4", "specialist", "setup_schematic_read_specialist", True,
             lambda a, s: judge4(a, note_lines(s.note), s.marks, s.silent, s.facts + "\n" + s.texts["note"], s.letters),
             lambda s: {"marks": _numbered(s.marks) or "(none)", "open": f"\n# The open points\n{_numbered(s.silent)}\n" if s.silent else ""}),
    Question("call5", "specialist", "setup_schematic_read_sort", True, lambda a, s: judge5(a, s.wrong, s.letters),
             lambda s: {"points": _numbered(s.wrong)}, when=lambda s: bool(s.wrong)),
)


def _prepared(v: dict[str, Any], folder: Path) -> tuple[dict[str, Any], Shown]:
    """The first fields of the outcome, from FI's own checks, and what the questions are asked with."""
    rec, facts, words, note = v["rec"], v["facts"], v["words"], note_text(v["note"])
    index = rec["index"] + ".png"
    own, line, measured = own_checks(rec, facts, words, note)
    letters = with_lines(v["png"], "" if v.get("lined") else line, folder / "shown.png")
    l1 = L.list1(rec, words, index)
    return dict(own=own, line=line, measured=measured, void=[]), Shown(
        facts, letters, (folder / "shown.png").read_bytes(), L.numbered(l1, L.untrue(l1, facts, rec)), L.list2(rec, words, index, facts),
        v["note"], L.marks(rec, words, index), {"facts": facts, "note": note, **(v.get("texts") or {})})


async def read(v: dict[str, Any], folder: Path, ask: Ask, prompts: dict[str, string.Template]) -> dict[str, Any]:
    """One reading of the picture ``v`` (``png``, ``rec`` its record, ``words`` its WORDS, ``facts`` the study's text, ``note`` its
    build note, ``lined`` when the picture carries FI's line about the scale already, ``texts`` more texts for the prompts):
    ``{"refused", "faults", "for_drawer", "wishes", "void", "line", ...}``, also written to ``folder/gate.json``. ``for_drawer``: the
    faults without the answers that could not be used, which are no fault of the picture. Raises :class:`NoAnswer`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out, s = await asyncio.to_thread(_prepared, v, folder)
    asked = []
    for q in QUESTIONS:
        if q.when(s):
            prompt = prompts[q.prompt].substitute(s.texts | q.texts(s))
            s.out[q.name] = await answered(q.name, prompt, s.picture if q.picture else None, lambda a, q=q: q.judge(a, s), folder, ask, out["void"])
            asked.append((q.tag, s.out[q.name]))
    out["dropped"] = s.dropped()
    for _, a in asked:
        a["faults"] = [f for f in a["faults"] if f not in out["dropped"]]
    out |= s.out
    out["for_drawer"] = out["own"] + [f"[{tag}] {f}" for tag, a in asked for f in a["faults"]]
    out["faults"] = out["for_drawer"] + [f"[void] {a['void']}" for _, a in asked if a["void"]]
    out["refused"] = bool(out["faults"])
    out["wishes"] = [w for _, a in asked for w in a.get("wishes", [])]
    (folder / "gate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


__all__ = ["NoAnswer", "QUESTIONS", "Question", "Reason", "Shown", "answered", "judge1", "judge2", "judge3", "judge4", "judge5", "own_checks",
           "parse", "read", "text2", "with_lines"]
