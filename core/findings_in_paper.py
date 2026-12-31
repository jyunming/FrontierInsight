"""What the open findings about the study's code mean for the paper: the parts that need no model and no engine state.

A second model reads the study's code and may leave findings nobody tested or repaired. The paper's writer never knew what
such a finding means for a result, so a paper stated as sure what the code cannot show (a check that compares a value with
itself, a comparison that a value typed by the code decides). A finding is not read by its kind or its words: one reader is
given the findings, the code and the finished paper, and says which statements cannot stand and what the results still
support (``agents/findings_in_paper.md``, ``Engine._read_findings_in_paper``). A sentence of the writer's goes to the
correction the claim check's own sentences go to (core/refuted_sentences.py); a row of one of FI's tables gets one sentence
in that table's caption, and a sentence the page trim moved to the supplement gets it behind it (:func:`with_notes`). A limit the paper gives although the code shows it is not one is corrected the
same way. What the reader is not sure of is kept in the record and changes nothing.

The finished paper of a commissioned study is read the same way for what the commission orders to be said with a result (a mark, a
qualification, the form of a value; ``agents/orders_in_paper.md``): the study worked it out and one table held it, while the
abstract gave the result as sure. An order counts only with words that stand in the commission (:func:`orders`).

It is read once more for what the study's program says of how it was run (core/program_notes.py;
``agents/notes_in_paper.md``): the writer is given those sentences and says them in one draft and leaves them out in the
next, so whether the paper tells them is asked of the finished paper.

The points of the last review, which no draft follows, are read the same way (``agents/review_in_paper.md``): almost every
paper went out with some, and of those that were true most could be mended by words. A point changes a sentence only when
the reader, shown the study's record, finds the statement cannot stand; a point about one of FI's own tables changes nothing.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import code_findings as _findings
from . import code_reach as _code_reach
from . import code_review as _code_review
from . import paper_patch
from . import paper_scope as _paper_scope
from . import refuted_sentences as _refuted
from . import supplement as _supplement

#: The reader's answer about one paper, under ``.fi/``.
RECORD = "findings_in_paper.json"
#: The readings of the finished paper, and the list of the record each one's finds are kept in.
READINGS = {"findings": "found", "orders": "ordered", "notes": "run_as", "review": "reviewed"}
#: What stands before the words a sentence has to say too, by reading.
_BY = {"orders": "The person who ordered the study orders this to be said with such a result",
       "notes": "The program that ran the study says of how it was run"}
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_BLOCK = re.compile(r"<!--\s*(/?)fi:fact-([\w-]+)")
_ID = re.compile(r"<<(\d+\.\d+)>>")
_CAPTION = re.compile(r"^(?:<<\d+\.\d+>>\s*)?\*\*Table [^*]+\*\*\s*(\S.*)$")
_CORRECTED = re.compile(r"\s*\[Corrected: .*\]$")


def open_ones(quest_root: Path) -> list[dict[str, Any]]:
    """The findings about the study's own code that nothing settled: not repaired, not refuted by the run's results, and
    about code the run calls. One that a later reading did not name again is among them: not naming it settles nothing."""
    never = _code_reach.never_run_in(quest_root)
    return [i for i in _findings.issues_of(_code_review.load(quest_root)).values()
            if isinstance(i, dict) and i.get("text") and i.get("readings") and i.get("outcome") != _findings.FIXED
            and not i.get("fi_own") and not i.get("refuted_by") and not never(i.get("file"), i.get("function"))]


def findings_block(issues: list[dict[str, Any]]) -> str:
    """The findings as the reader is shown them, one line each with its id."""
    def line(i: dict[str, Any]) -> str:
        again = "" if (i["readings"][-1] or {}).get("status") == "open" else " [a later reading did not repeat it]"
        why = " ".join(str(i.get("why") or "").split())
        return (f"- {i['id']}{again} ({i.get('file') or 'no file'}, {i.get('function') or 'no function'}): "
                f"{' '.join(str(i['text']).split())}" + (f" Why: {why}" if why else ""))

    return "\n".join(line(i) for i in issues)


def orders(reply: dict[str, Any], words: str) -> dict[str, str]:
    """``{id: the order's words}`` of the reader's answer: what is ordered to be said with a result, each with words that stand
    in ``words`` (the commission's own)."""
    def fold(text: Any) -> str:
        return re.sub(r"[\W_]+", "", str(text or "")).lower()

    held = fold(words)
    return {str(o.get("id") or "").strip(): " ".join(str(o["words"]).split()) for o in reply.get("orders") or []
            if isinstance(o, dict) and len(fold(o.get("words"))) > 5 and fold(o["words"]) in held}


def with_supplement(paper: str, quest_root: Path) -> str:
    """``paper`` with the supplement that ships with it after it, for a reader: the supplement's tables are FI's own."""
    try:
        more = (quest_root / _supplement.FILE).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        more = ""
    return f"{paper.rstrip()}\n\n<!-- fi:fact-supplement -->\n{more}\n<!-- /fi:fact-supplement -->\n" if more else paper


def readings_made(record: dict[str, Any]) -> dict[str, Any]:
    """The answers a kept record holds, by reading (:data:`READINGS`); a record an older FI wrote holds the first's only."""
    answer = record.get("answer")
    if not isinstance(answer, dict):
        return {}
    return {"findings": answer} if "statements" in answer else {k: v for k, v in answer.items() if k in READINGS}


def _plain(text: Any) -> str:
    """``text`` on one line without its citation marks: a claim about the study, not about the source it stands beside."""
    return re.sub(r" +(?=[.,;])", "", " ".join(paper_patch._CITE_RE.sub("", str(text or "")).split()))


def _sentence(line: str) -> str:
    """The text of a ``line`` of the supplement that is no caption, row or heading, without its ids, its list mark and the
    correction behind it: what a note about it is kept under (``""`` for another line)."""
    said = " ".join(_ID.sub(" ", line).split())
    return "" if said.startswith(("|", "#", "**", "<!--")) else _CORRECTED.sub("", said.removeprefix("- "))


def table_titles(marked: str, noted: dict[str, list[str]]) -> dict[str, str]:
    """``{id: what a note about it is kept under}`` for every line of FI's own blocks in ``marked``
    (:func:`core.paper_scope.mark`): the title of its table, the text itself for a sentence of the supplement, ``""`` for
    another sentence FI wrote from its records. One of FI's values inside a sentence of the writer's makes no block of it.
    ``noted``: the notes the captions already carry (an earlier reading's), by the title without them."""
    inside, title, out = "", "", {}
    first: list[str] = []  # an id that stands before a block's opening mark is its first line's
    for line in marked.splitlines():
        if marks := list(_BLOCK.finditer(line)):
            inside, title = "" if marks[-1].group(1) else marks[-1].group(2), ""
            first = _ID.findall(line) if inside and not re.sub(r"<!--.*?-->|<<\d+\.\d+>>|\s", "", line) else []
            continue
        if not inside:
            continue
        if m := _CAPTION.match(line):
            title = _ID.sub("", m.group(1)).replace("  ", " ").strip()
            title = next((t for t, said in noted.items() if title == _caption(t, said)), title)
        # a line that is neither a caption nor a row (a sentence moved to the supplement) is about no table
        about = title if m or _ID.sub("", line).lstrip().startswith("|") else _sentence(line) if inside == "supplement" else ""
        for ident in [*first, *_ID.findall(line)]:
            out[ident] = about
        first = first if not line.strip() else []
    return out


def read(reply: dict[str, Any], places: dict[str, Any], titles: dict[str, str], known: set[str],
         ordered: dict[str, str] | None = None, reading: str = "orders") -> tuple[list[dict[str, Any]], dict[str, list[str]], list[str]]:
    """``(claims, notes, found)`` of the reader's answer: the statements it is sure cannot stand as claims of the claim check (fault
    ``wording``, about the study), placed by FI's ids, for each of FI's tables (by title) and each sentence of the
    supplement (by its text) the sentences it needs, and what was found of every such statement, in the prose or in a table. A statement with no id FI issued, or about a finding FI did not give, is dropped. ``ordered``: the finding is one
    of the orders of the commission (:func:`orders`), or with ``reading`` ``notes`` one of the program's sentences
    (:func:`core.program_notes.by_id`), its words by its id. What the program says of how the study was run is a fact: one of
    its sentences the reader finds nowhere in the paper is said at the first place it names, sure of that place or not."""
    untold = {str(n.get("id") or "").strip() for n in reply.get("notes") or [] if isinstance(n, dict)
              and n.get("told") == "no" and n.get("kind") in ("done", "limit")} if reading == "notes" else set()
    claims: list[dict[str, Any]] = []
    notes: dict[str, list[str]] = {}
    found: list[str] = []
    for name, is_limit in (("statements", False), ("false_limits", True)):
        given = reply.get(name)
        for s in given if isinstance(given, list) else []:
            if not isinstance(s, dict) or (of := str(s.get("finding") or "").strip()) not in known:
                continue
            if s.get("sure") is not True and of not in untold:
                continue
            why = " ".join(str(s.get("why") or "").split())
            where = [p for p in _paper_scope.read_places(s.get("ids"), places) if p["passage"]]
            instead = " ".join(_refuted._with_latex(str(s.get("should_say") or ""), " ".join(p["passage"] for p in where)).split())
            prose = [p for p in where if p["id"] not in titles]
            if reading == "review" and not prose:
                continue  # FI's own tables are FI's record: a reviewer's point adds nothing to them
            nothing = instead.strip(" .").lower() in ("", "nothing")
            if not why or not where or (ordered and nothing):
                continue
            untold.discard(of)
            evidence = (f"{_BY[reading]}: \"{ordered[str(s['finding']).strip()]}\". "
                        f"{why} The sentence has to say it too: {instead}" if ordered
                        else f"The code shows that what this sentence gives as a limit of the results is not true: {why}" if is_limit
                        else f"{why} What the results still support: {'nothing' if nothing else instead}")
            # what a reader of the paper is told, when the sentence stays as it is
            told = f"{why} The paper should also say: {instead}" if ordered else f"This is not true as a limit of the results: {why}" if is_limit else why
            says = _plain(s.get("says"))
            found.append(f"{says}: {evidence}" if says and not is_limit else evidence)
            if prose:
                claims.append({
                    "claim": _plain(prose[0]["passage"]) if is_limit or not says else says,
                    "basis": "unsupported", "fault": "wording", "about": "study", "keys": [], "citation_index": None,
                    "quote": "", "evidence": evidence, "said": told, "where": prose, "finding": str(s["finding"]).strip()})
            if reading == "review":
                continue
            if instead := (f"Not shown by the results: {says}" if says else "") if nothing else instead:
                for title in dict.fromkeys(titles[p["id"]] for p in where if p["id"] in titles):
                    if title and instead not in notes.setdefault(title, []):
                        notes[title].append(instead)
    return claims, notes, found


def _caption(title: str, notes: list[str]) -> str:
    said = " ".join(n if n.endswith((".", "!", "?")) else n + "." for n in notes)
    return f"{title}{'' if title.endswith('.') else '.'} {said}" if said else title


def with_notes(text: str, notes: dict[str, list[str]]) -> str:
    """``text`` (FI's tables, each a caption line and its rows, or a part of the supplement) with the sentences of ``notes``
    at the end of the caption of the table each is about, or behind the sentence of the supplement it corrects. A line that
    carries its notes is left as it is."""
    def line_with(line: str) -> str:
        if m := _CAPTION.match(line):
            said = notes.get(m.group(1).strip())
            return _caption(line.rstrip(), said) if said else line
        said = notes.get(_sentence(line)) if _sentence(line) and not _CORRECTED.search(line) else None
        return f"{line.rstrip()} [Corrected: {_caption('', said).strip(' .')}.]" if said else line

    return "\n".join(line_with(line) for line in text.split("\n"))


def supplement_key(quest_root: Path) -> str:
    """What the supplement's parts hold now, as a hash (``""`` without one): a reading saw them with the paper. FI's lines
    above the first part, which say why each part is there, are not part of it, nor is the list of how the bounds of the
    text were judged: it follows the text, so a corrected sentence would make the supplement one that was not read."""
    try:
        text = (quest_root / _supplement.FILE).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    text = text.split(f"\n## {_supplement._TITLES[_supplement.BOUNDS]}\n")[0]
    return hashlib.sha256(text[max(text.find("\n## "), 0):].encode("utf-8")).hexdigest()


def results_key(quest_root: Path, result_json: Any) -> str:
    """What the answer is about: the code that ran, its results and the findings still open. A run after it, or a finding
    settled after it, makes the answer an old one."""
    held = json.dumps([result_json or {}, sorted(str(i["id"]) for i in open_ones(quest_root))], sort_keys=True, default=str)
    return hashlib.sha256(f"{_code_review.version(quest_root / 'code')}\n{held}".encode()).hexdigest()


def load(quest_root: Path, result_json: Any) -> dict[str, Any]:
    """The kept answer, when it is about the code, the results and the open findings as they are now; else ``{}``. Never raises."""
    try:
        rec = json.loads((quest_root / ".fi" / RECORD).read_text(encoding="utf-8"))
        return rec if isinstance(rec, dict) and rec.get("results") == results_key(quest_root, result_json) else {}
    except Exception:  # noqa: BLE001 -- a record FI cannot read adds nothing
        return {}


def usable_notes(notes: dict[str, list[str]], untraced: Callable[[str], set[str]], paper: str) -> dict[str, list[str]]:
    """``notes`` without the sentences that type a number neither ``paper`` holds nor FI can trace to the plan, the topic or
    its records."""
    held = set(_NUMBER.findall(paper))
    kept = {t: [n for n in ns if not {x for x in untraced(n) if x.lstrip("-") not in held} and "|" not in n and "{{" not in n and "<!--" not in n] for t, ns in notes.items()}
    return {t: ns for t, ns in kept.items() if ns}


def evidence_part(record: dict[str, Any]) -> str:
    """For the claim check's second reading: what the reader found, so that a sentence corrected to it is not called wrong."""
    asked = [f"- {line}" for line in record.get("ordered") or []]
    lines = [f"- {line}" for line in record.get("found") or []]
    run_as = [f"- {line}" for line in record.get("run_as") or []]
    reviewed = [f"- {line}" for line in record.get("reviewed") or []]
    said = ("WHAT WAS ORDERED TO BE SAID WITH SOME RESULTS (a reader of the order and the paper; a sentence that says it with the "
            "result is `experiment`, and one that gives such a result without it is `unsupported`, fault `wording`):\n" + "\n".join(asked)) if asked else ""
    if run_as:
        said += ("\n\n" if said else "") + (
            "HOW THE STUDY WAS RUN, WHERE THE PAPER DID NOT TELL IT (a reader of what the program says and the paper; a sentence "
            "that tells it is `experiment`, and one that tells the step in another way is `unsupported`, fault `wording`):\n" + "\n".join(run_as))
    if reviewed:
        said += ("\n\n" if said else "") + (
            "WHAT THE RECORD SHOWS OF SOME STATEMENTS A REVIEWER DOUBTED (a reader of the record and the paper; a sentence that says "
            "no more than what is still supported is `experiment`, and one that still makes the statement is `unsupported`, fault "
            "`wording`):\n" + "\n".join(reviewed))
    if not lines:
        return said
    return (said + "\n\n" if said else "") + ("WHAT THE CODE MAKES OF SOME RESULTS (a reader of the code and the paper; it decides over the numbers of the "
            "evidence block: a sentence that says a result named here was not measured, not tested or holds only as far as "
            "said here is `experiment`, and one that states such a result as sure is `unsupported`, fault `wording`):\n"
            + "\n".join(lines))
