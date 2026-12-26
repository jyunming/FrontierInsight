"""Figure captions written by the model that looks at the pictures, held to what the paper and FI's records say.

A caption FI composes from the axis labels alone ("Step (s).") leaves the reader to guess what the colours, the marks and
the case are. After the draft is written, one call shows the model every figure of the run with the draft and FI's record of
the picture, and asks for the captions (``agents/figure_captions.md``). A caption is kept with the picture it was written for;
a figure drawn again has none until it is asked for again, and a figure with none carries the one FI composes
(:func:`core.engine_base._figure_caption_text`)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

FILE = ".fi/written_captions.json"
MOST_WORDS = 90  # asked for 60; a longer one is cut at a sentence
_RECORD_KEYS = ("title", "xlabel", "ylabel", "xscale", "yscale", "ylim", "series", "texts", "errorbars", "place", "unlabelled_curves")
_MOST_RECORD = 9000
_DIGITS = r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_NUMBER = re.compile(r"(?<![\w.])" + _DIGITS + r"(?!-?D\b|\d)")  # "2 kg" and "2kg", not the 1 of a name like "R1" nor "3D"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z$\"(])")
_MATH = re.compile(r"\$[^$]*\$")


def picture(root: Any, name: str) -> Path | None:
    """The picture of the figure ``name`` as the paper prints it: its paper copy when there is one."""
    for folder in ("figures/paper", "figures"):
        path = Path(root) / folder / Path(name).name
        if path.is_file():
            return path
    return None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kept(root: Any) -> dict[str, dict[str, str]]:
    try:
        data = json.loads((Path(root) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def caption(root: Any, name: str) -> str:
    """The caption kept for the figure ``name``, ``""`` when there is none for the picture as it stands now."""
    entry = _kept(root).get(Path(name).name) if root else None
    path = picture(root, name) if isinstance(entry, dict) else None
    try:
        return str(entry.get("caption") or "") if path is not None and entry.get("of") == _sha(path) else ""
    except OSError:  # the picture cannot be read just now: the paper gets the caption FI composes
        return ""


def wanting(root: Any, names: list[str]) -> list[str]:
    """The figures of ``names`` whose picture stands and has no caption yet."""
    return [n for n in names if picture(root, n) is not None and not caption(root, n)]


def let_go(root: Any, names: list[str], paper: str, records: dict[str, Any]) -> list[str]:
    """Forget the kept captions that the paper as it reads now, with each figure's record, no longer supports (a number the
    rewrite changed), so they are asked for again; their figures."""
    entries = _kept(root)
    kept = {n: str((entries.get(Path(n).name) or {}).get("caption") or "") for n in names}
    gone = [n for n, words in kept.items() if words and held_to(words, paper + "\n" + records_block(records, [n])) != words]
    for name in gone:
        entries.pop(Path(name).name, None)
    if gone:
        (Path(root) / FILE).write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    return gone


def records_block(records: dict[str, Any], names: list[str]) -> str:
    """What FI measured on each picture, as the prompt gives it."""
    out = []
    for name in names:
        record = records.get(name) or {}
        axes = [{k: ax[k] for k in _RECORD_KEYS if ax.get(k)} for ax in record.get("axes") or [] if isinstance(ax, dict)]
        said = {k: v for k, v in (("axes", axes), ("texts", record.get("texts")), ("note", record.get("note"))) if v}
        out.append(f"### {name}\n" + (json.dumps(said, ensure_ascii=False, default=str)[:_MOST_RECORD] if said else "(nothing recorded)"))
    return "\n\n".join(out)


def _values(text: str) -> set[float]:
    return {float(n) for n in _NUMBER.findall(text)}


def _loose_numbers(text: str) -> set[float]:
    """Every number that stands anywhere in ``text``, with the ones a letter or a unit touches ("5kg", "R1")."""
    return {float(n) for n in re.findall(_DIGITS, text)}


def held_to(text: str, source: str) -> str:
    """``text`` as a caption may be printed: one line, no opening "Figure N", without each sentence that gives a number
    ``source`` (the paper and the record) does not hold, and cut at a sentence after :data:`MOST_WORDS` words. ``""`` when
    its first sentence, which says what is shown, does not stand."""
    line = re.sub(r"^\W*(?:Figure|Fig\.?)\s*\d+\W+", "", " ".join(str(text or "").split()), flags=re.I)
    known = _loose_numbers(source)
    kept: list[str] = []
    for i, sentence in enumerate(s for s in _SENTENCE_END.split(line) if s.strip()):
        if _values(sentence) - known or _MATH.sub("", sentence).count("$"):
            if i == 0:
                return ""
            continue
        if kept and len(" ".join([*kept, sentence]).split()) > MOST_WORDS:
            break
        kept.append(sentence)
    out = " ".join(kept).strip()
    return out + "." if out and out[-1] not in ".!?" else out


def keep(root: Any, answer: Any, names: list[str], paper: str, records: dict[str, Any] | None = None) -> list[str]:
    """Keep the captions of the model's ``answer`` for the figures ``names``, each held to the ``paper`` and to its own
    figure's record (:func:`held_to`); the figures that have one now."""
    found = answer.get("captions") if isinstance(answer, dict) else None
    entries = _kept(root)
    done = []
    for item in found if isinstance(found, list) else []:
        name = Path(str(item.get("file") or "")).name if isinstance(item, dict) else ""
        path = picture(root, name) if name in names else None
        source = paper + "\n" + records_block(records or {}, [name])
        words = held_to(str(item.get("caption") or ""), source) if path is not None else ""
        if words:
            entries[name] = {"of": _sha(path), "caption": words}  # type: ignore[arg-type]
            done.append(name)
    if done:
        path = Path(root) / FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    return done
