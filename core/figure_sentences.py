"""What the paper says about its own figures, read once beside the pictures and corrected where a picture shows otherwise.

The writer never sees a picture: it has the plan's words for a figure and FI's record of the saved file, and the claim check
and the review read text. So a sentence that says a line is drawn, a mark is there or a curve lies highest was read by nobody
who could see that it is not so. After the captions are written, one call shows the model the run's pictures with only the
passages that name them and FI's records (``agents/figure_sentences.md``), and returns the false sentences with the same
sentence corrected. FI holds each to the rules of every correction (:func:`core.refuted_sentences.replacement_problem`): a
sentence that cannot be corrected under them stays as written and is said in the run log.

A model that cannot read images writes no caption either, so only the figures with a written caption are read; the same
passages with the same pictures are not read twice (:data:`FILE`)."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import paper_patch, refuted_sentences, written_captions

FILE = ".fi/figure_sentences.json"
_NOT_TEXT = ("![", "|", "#", "<!--", "```", "~~~")


def passages(text: str, numbers: set[int]) -> list[str]:
    """The paragraphs and list items of ``text`` that name one of the figures ``numbers``."""
    from generation._figure_captions import numbers_named

    lines = [line.strip() for line in text.split("\n")]
    return [line for line in lines if line and not line.startswith(_NOT_TEXT) and numbers_named(line) & numbers]


def key(root: Any, shown: list[str], names: list[str]) -> str:
    """What was read: the passages and the pictures as they are."""
    out = hashlib.sha256("\n".join(shown).encode("utf-8"))
    for name in names:
        path = written_captions.picture(root, name)
        out.update(name.encode("utf-8") + (path.read_bytes() if path is not None else b""))
    return out.hexdigest()


def was_read(root: Any, of: str) -> bool:
    try:
        return json.loads((Path(root) / FILE).read_text(encoding="utf-8")).get("of") == of
    except (OSError, ValueError, AttributeError):
        return False


def keep(root: Any, of: str, found: list[dict[str, str]]) -> None:
    """Keep what was read (:func:`key`, of the paper as it is now) and what became of each sentence found."""
    path = Path(root) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"of": of, "found": found}, ensure_ascii=False, indent=1), encoding="utf-8")


def corrected(text: str, shown: list[str], answer: Any, untraced: Callable[[str], set[str]]) -> tuple[str, list[dict[str, str]]]:
    """``text`` with the false sentences of the model's ``answer`` corrected or taken out, and what became of each. A
    sentence is changed only where it stands word for word, once, in the passages ``shown``; every other character stays."""
    from generation._figure_captions import numbers_named

    listed = answer.get("wrong") if isinstance(answer, dict) else None
    if not isinstance(listed, list):
        raise ValueError("the answer has no list of sentences")
    found: list[dict[str, str]] = []
    for item in listed:
        if not isinstance(item, dict) or not isinstance(item.get("instead"), str):
            continue
        old, new = str(item.get("sentence") or "").strip(), " ".join(item["instead"].split())
        if not old or old == new:
            continue
        at = text.find(old)
        why = ""
        if text.count(old) != 1 or not any(old in p for p in shown):
            why = "it does not stand once in the passages as quoted"
        elif new:
            why = refuted_sentences.replacement_problem(old, new, untraced) or (
                "" if numbers_named(new) <= numbers_named(old) else "it names another figure")
        elif not (old[-1] in ".!?" and (at == 0 or text[at - 1] == "\n" or text[:at].rstrip()[-1:] in tuple(".!?"))):
            why = "only a whole sentence is taken out"
        elif paper_patch._CITE_RE.search(old):
            why = "it cites a source"
        if not why:
            try:
                text = paper_patch.apply_edits(text, len(text), [paper_patch.Edit(old, new)]).text
            except paper_patch.PatchError as e:
                why = str(e)
        found.append({"file": Path(str(item.get("file") or "")).name, "sentence": old, "shows": str(item.get("shows") or ""),
                      "instead": new, "left": why})
    return text, found
