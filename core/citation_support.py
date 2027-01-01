"""Every citation in the final paper is backed by the retrieved text of the source it names, or it is fixed.

The claim check (``Engine._node_claim_check``) asks one model which claims the paper makes and grounds each in ONE
source; a bracket naming several sources was judged through one of them, a citing sentence the model did not list was
not judged at all, and a sentence it found unsupported only started another rewrite that the iteration budget could
end. This module is the check that runs last, on the text that will be delivered, and it cannot be exhausted:

1. **Every (sentence, source) pair** the text cites is listed from the text itself (:func:`find_sites`), including each
   number of ``[2, 5]`` and each ``[W3]``.
2. **Rules no model can loosen** (:func:`pre_problem`, :func:`post_problem`) only ever add "unsupported": a retracted
   source or one with no retrieved text, a number the sentence states that is in neither the source nor the run's own
   results, a source whose retrieved text is only a snippet, a contents list or a title (it supports "X studied Y", not
   a number, a method or a finding), and a quote that is not in the source's own text, or that is in it but under the
   minimum length (its reason says so). A source is read against its
   own part of the sentence (:func:`own_part`): a bracket closes the part before it, so in "A [1], and B [2]." the
   words and numbers of B are [2]'s claim, not [1]'s. A pair this frees that the reader then does not answer is
   settled by the reading of the whole sentence, as before.
3. **A reader judges the rest** (``agents/citation_check.md``): is there a passage of the retrieved text that says what
   the sentence takes from the source? The reader is the step a person routes with ``provider.node_providers.citation_check``
   and, while that is not set, the plan's checks' reader (``core/review_pairs.py``). A "supported" whose passage FI finds
   in the source but too short is asked once more, within the reader's calls, for a longer copy of it, with the place FI
   found it in shown (``agents/citation_check_note.md``).
4. **What is unsupported is fixed, by FI, never by a person** (``agents/citation_repair.md``): cite another retrieved
   source that does say it (its quote is looked up in that source), reword the sentence to what the source does say,
   drop the citation (the sentence rests on the paper's own result), or drop the sentence. A fix is read once more by
   the reader before it stands; anything the reply leaves unresolved or the reader does not confirm is settled by a rule
   that needs no model (:func:`settle`). A citation is never kept unsupported and the paper is never stopped for this.
   A sentence that rule leaves bare because its source was read and does not say it is taken out when the claim check's
   second reading, after this check, answers that no source it asks about says it either (:func:`rests_on_nothing`).

The orchestrator :func:`check_paper` is pure over its callbacks (the two model calls, the saving of the record, the
quote test), so it is tested with scripted replies. Every model call is counted in the record BEFORE it is made, so a
resume never asks again for one it already spent, and each kind of call has a cap.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from . import paper_patch as _pp
from .knowledge import _content_stems
from .passages import rank_by_relevance
from .source_text import readable

#: Where the engine keeps the record of this check (under ``.fi/``), the paper's ledger of it, and its receipt.
FILE = "citation_check.json"
LEDGER_JSON = "paper/citations.json"
LEDGER_MD = "paper/CITATIONS.md"

#: Model calls, per distinct final paper: the reader's judgement (the second is for the pairs the first left unanswered
#: or backed with a passage too short), the repair, and the reader's second look at the fixes it made. And the most in a
#: quest, over every paper it checks.
MAX_JUDGE_CALLS = 2
MAX_REPAIR_CALLS = 1
MAX_VERIFY_CALLS = 1
MAX_CALLS_IN_QUEST = 24
#: Pairs the reader judges in one call. A paper with more is read in several calls, so a normal paper is covered whole
#: within the cap: the cap for a paper is one call per batch plus ``MAX_JUDGE_CALLS - 1`` for the pairs a reply left out
#: or backed with a passage too short. Each pair brings its own share of its source's text
#: (``core.engine_base._CITATION_SOURCE_CHARS``), so a call holds about 180,000 characters of sources.
BATCH_PAIRS = 20

#: A sentence that names this many words its source's title, authors and stored text do not, when that text is only a
#: snippet, a contents list or a title, says more than the source shows (the same bar as the title-only rule).
UNEXPLAINED_STEMS = 4
#: A retrieved text with fewer than this many prose sentences (eight words or more) is a snippet or a contents list.
_PROSE_SENTENCES = 3
_PROSE_WORDS = 8

_PART = r"(?:W\d+|\d+(?:\s*[–-]\s*\d+)?)"
CITE_RE = re.compile(rf"\[({_PART}(?:\s*[,;]\s*{_PART})*)\]")
_NOT_PROSE_RE = re.compile(r"`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]+\$", re.DOTALL)
#: FI's Run paragraph and its names of the settings (core/paper_facts.py ``run_facts_text``, ``value_names``): FI's own words from its records, filled again on every
#: render, labels included (a published value's source, as the References number it). Not the writer's citation.
_FI_RUN_RE = re.compile(r"<!-- fi:fact-(run_facts|value_names) -->.*?<!-- /fi:fact-\1 -->", re.DOTALL)
#: A value FI wrote from its own records, with the key that names it (core/paper_values.py): every number of it, the count of
#: trials and the ends of its interval too, is the study's own and never a source's.
_FI_VALUE_RE = re.compile(r"<!-- fi:v (?:(?!-->).)*-->(.*?)<!-- /fi:v -->", re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REFERENCES_RE = re.compile(r"^#{1,6}\s*references\s*$", re.IGNORECASE | re.MULTILINE)
_FURTHER_READING_RE = re.compile(r"^#{1,6}\s*further\s+reading\s*$", re.IGNORECASE | re.MULTILINE)
_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*%?")
_SENTENCES_RE = re.compile(r"(?<=[.!?])\s+")
_ACTIONS = ("cite_other", "reword", "drop_citation", "drop_sentence")
_TAIL_RE = re.compile(r"[.!?]+[\s*_)\]\"']*$")


# --- the pairs -----------------------------------------------------------------------------------------------------


def labels_in(inside: str) -> list[str]:
    """The source labels one bracket names, ranges spelled out (``2–4`` is 2, 3, 4)."""
    out: list[str] = []
    for part in re.split(r"[,;]", inside):
        part = part.strip()
        if not part:
            continue
        if part.startswith("W"):
            out.append(part)
            continue
        ends = [int(x) for x in re.split(r"[–-]", part) if x.strip()]
        out += [str(n) for n in range(ends[0], min(ends[-1], ends[0] + 50) + 1)]
    return out


def without_citations(text: str, labels: set[str] | frozenset[str] | None) -> str:
    """``text`` with the citation brackets that name one of ``labels`` (the quest's sources) taken out, with the space
    before each, for plan text FI quotes into a line it writes itself: the plan's marker was never put through this check,
    so FI cannot vouch for it. A bracket glued to a word (``x[0]``) or naming a label that is not a source (``[0, 1]``)
    is not a citation and stays; without ``labels`` nothing is taken out."""
    if not labels:
        return str(text)

    def drop(m: re.Match[str]) -> str:
        return "" if all(lb in labels for lb in labels_in(m.group(1))) else m.group(0)

    return re.sub(r"[ \t]+" + CITE_RE.pattern, drop, str(text)).strip()


def plan_source_numbers(listed: list[dict[str, str]], paper_sources: list[tuple[str, str, str]],
                        cited: int | None = None) -> dict[str, str]:
    """``{plan label: the paper's label}`` for each source the plan lists (``core.plan.listed_sources``): the plan numbered
    its sources before the paper's list existed, so a plan text's ``[12]`` is the paper's ``[4]`` when the same source is
    the paper's fourth. ``paper_sources`` are the paper's ``(label, title, doi)``; a source is the same by DOI, else by its
    whole title. A plan source the paper's References do not list (a number above ``cited``) maps to ``""``: its number
    is nothing the paper holds."""
    def squash(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", (text or "").lower())

    out: dict[str, str] = {}
    for src in listed:
        label, title, doi = str(src.get("label") or "").upper(), squash(src.get("title") or ""), str(src.get("doi") or "").lower()
        found = ""
        for plabel, ptitle, pdoi in paper_sources:
            same = bool(doi and doi == str(pdoi or "").lower().strip()) or bool(title and (
                title == squash(ptitle) or len(title) >= 25 and title in squash(ptitle)))
            if same:
                found = plabel if not (plabel.isdigit() and cited is not None and int(plabel) > cited) else ""
                break
        if label:
            out[label] = found
    return out


def plan_text_to_paper(text: str, numbers: dict[str, str]) -> str:
    """``text`` taken from the plan, with the source numbers in its brackets turned into the paper's (``numbers``:
    :func:`plan_source_numbers`). A bracket counts only when every label in it is a source the plan lists, as in
    :func:`without_citations`, and is no index (``x[1]``), link or code; one whose source the paper does not list goes, with
    the space before it, never a number that is another work's. Without ``numbers`` the text is as it was."""
    if not numbers:
        return str(text)
    text = str(text)
    spans = [(m.start(), m.end()) for m in _NOT_PROSE_RE.finditer(text)]

    out: list[str] = []
    last = 0
    turned = -1  # where the last bracket turned ends: one written right after it is a source too, not an index
    for m in CITE_RE.finditer(text):
        before = text[m.start() - 1:m.start()] if m.start() else ""
        labels = labels_in(m.group(1))
        if (text[m.end():m.end() + 1] == "(" or before.isalnum() or before in ("_", ")") or (before == "]" and m.start() != turned)
                or any(a <= m.start() < b for a, b in spans) or not all(lb in numbers for lb in labels)):
            continue
        mapped = [numbers[lb] for lb in labels if numbers[lb]]
        start = m.start()
        if not mapped:  # the paper holds none of its sources: the bracket goes, with the space before it
            while start > last and text[start - 1] in " \t":
                start -= 1
        out += [text[last:start], f"[{_bracket_text(mapped)}]" if mapped else ""]
        last = turned = m.end()
    return "".join(out) + text[last:]


def references_start(paper: str) -> int:
    """Where the paper's ``## References`` section begins (the end of the text that cites), or its length."""
    m = _REFERENCES_RE.search(paper or "")
    return m.start() if m else len(paper or "")


def cited_text_end(paper: str) -> int:
    """Where the text that cites ends: the first of the paper's ``## References`` and ``## Further reading`` headings, or
    its length. FI writes both lists itself, so neither is prose a citation fix may edit (a paper with web sources only
    has no References, and its Further reading must not be read as sentences)."""
    ends = [m.start() for m in (_REFERENCES_RE.search(paper or ""), _FURTHER_READING_RE.search(paper or "")) if m]
    return min(ends) if ends else len(paper or "")


@dataclass
class Site:
    """One sentence of the paper that cites, as an exact span of its text."""

    start: int
    end: int
    text: str
    labels: list[str]
    kind: str  # "prose" | "list" | "table" | "figure": only prose is ever cut out whole
    key: str = ""  # names the sentence in the record: its words, and which of the same words it is


def find_sites(paper: str) -> list[Site]:
    """Every sentence of the paper's text that cites a source, with the labels it names. Brackets in inline code or
    math, a bracket followed by ``(`` (a link), a bracket holding 0 or a year-sized number, and FI's Run paragraph are
    not citations."""
    end = cited_text_end(paper)
    region = paper[:end]
    spans = [(m.start(), m.end()) for m in _NOT_PROSE_RE.finditer(region)]
    spans += [(m.start(), m.end()) for m in _FI_RUN_RE.finditer(region)]
    sites: list[Site] = []
    seen: dict[str, int] = {}
    for start, stop, _block in _pp.sentence_units(region):
        seg = region[start:stop]
        if seg.lstrip().startswith("#"):
            continue
        labels: list[str] = []
        for m in CITE_RE.finditer(seg):
            at = start + m.start()
            if region[start + m.end():start + m.end() + 1] == "(" or any(a <= at < b for a, b in spans):
                continue
            found = labels_in(m.group(1))
            numbers = [int(x) for x in found if x.isdigit()]
            if any(n == 0 or n >= 1000 for n in numbers):
                continue
            labels += [x for x in found if x not in labels]
        if not labels:
            continue
        line_start = region.rfind("\n", 0, start) + 1
        line_end = region.find("\n", start)
        if seg.lstrip().startswith("|"):
            kind = "table"
        elif seg.lstrip().startswith("!["):
            kind = "figure"
        elif _pp._LIST_MARK_RE.match(region[line_start:line_end if line_end >= 0 else len(region)]):
            kind = "list"
        else:
            kind = "prose"
        digest = hashlib.sha1(" ".join(seg.split()).encode("utf-8")).hexdigest()[:10]
        seen[digest] = seen.get(digest, 0) + 1
        sites.append(Site(start, stop, seg, labels, kind, digest if seen[digest] == 1 else f"{digest}.{seen[digest]}"))
    return sites


def pair_key(site: Site, label: str) -> str:
    return f"{site.key}:{label}"


# --- what a source's retrieved text can show -------------------------------------------------------------------------


@dataclass
class Source:
    """A citable source as the check sees it: the words of its retrieved text, never a model's reading of a figure."""

    label: str
    title: str
    text: str
    full: bool = False  # the retrieved text is the source's full text
    authors: list[str] = field(default_factory=list)
    retracted: bool = False
    usable: bool = True  # may a fix cite it (a web page the Further reading no longer lists may not)
    flagged: bool = False  # FI found text in it hidden from a reader or addressed to a model (core/source_text.py)
    # FI has not read the work: its text is what another of the paper's sources writes about it (core/named_works.py)
    second_hand: bool = False
    record_only: bool = False  # FI holds only the work's library record (core/named_works.py): it backs who, what subject and when
    # For a paper the person supplied whose whole text FI holds, the characters of its own text a prompt may show (its
    # share of the limits that give the plan and the writer a supplied paper whole); None for any other source (one FI
    # found, a retracted one, one FI holds only the first part of), which is shown as an excerpt.
    whole_limit: int | None = None

    def __post_init__(self) -> None:
        self.text = readable(self.text)  # what a prompt shows of it is what a passage is looked up in

    def whole(self) -> bool:
        """Whether the reader and the repair are shown this source's whole text: a supplied paper within its limit."""
        return self.whole_limit is not None and bool(self.text.strip()) and len(self.text) <= self.whole_limit

    def kind(self) -> str:
        """``full text`` | ``abstract`` | ``snippet or contents list`` | ``title only`` | ``nothing`` | ``what another
        source says of it`` | ``library record only``: what the text is."""
        body = self.text.strip()
        if not body:
            return "nothing"
        if self.full:
            return "full text"
        if self.second_hand:
            return "what another source says of it"
        if self.record_only:
            return "library record only"
        # What the search returned about the source, not a page fetched after it (which may be a login page).
        head = body.partition("---FULL TEXT")[0].strip() or body
        if len(head.replace(self.title, "", 1).strip()) < 100:
            return "title only"
        return "abstract" if _prose_sentences(head, self.title) >= _PROSE_SENTENCES else "snippet or contents list"


def _prose_sentences(text: str, title: str = "") -> int:
    body = text.strip()
    if title and body.startswith(title):
        body = body[len(title):]
    return sum(1 for s in _SENTENCES_RE.split(body) if len(s.split()) >= _PROSE_WORDS)


def _numbers(sentence: str) -> list[str]:
    """The numbers a sentence states in its prose (not the citation brackets, not math or code): a decimal, a
    percentage or an integer of two digits or more, and not a year. A lone digit is a count or a step, not a finding. The
    key of a value FI fills (in a comment) is not prose."""
    text = _NOT_PROSE_RE.sub(" ", CITE_RE.sub(" ", _COMMENT_RE.sub(" ", sentence)))
    out: list[str] = []
    for m in _NUMBER_RE.finditer(text):
        tok = m.group(0).rstrip("%").replace(",", "")
        digits = tok.replace(".", "")
        if len(digits) < 2 and "." not in tok and not m.group(0).endswith("%"):
            continue
        if tok.isdigit() and len(tok) == 4 and 1500 <= int(tok) <= 2100:
            continue
        if tok not in out:
            out.append(tok)
    return out


class OwnNumbers:
    """The numbers this study's own results hold (as written), so a number the paper states that comes from the run is
    told from one a source has to show. A number is the run's when it equals one to the decimals it is written to."""

    def __init__(self, tokens: Any = ()) -> None:
        self.tokens = {str(t).rstrip("%").replace(",", "") for t in tokens}
        self.floats: list[float] = []
        for t in self.tokens:
            try:
                self.floats.append(float(t))
            except ValueError:
                continue
        self.floats.sort()

    def __contains__(self, token: object) -> bool:
        tok = str(token).rstrip("%").replace(",", "")
        if tok in self.tokens:
            return True
        try:
            value = float(tok)
        except ValueError:
            return False
        tol = 0.51 * 10 ** -(len(tok.split(".")[1]) if "." in tok else 0)
        i = bisect.bisect_left(self.floats, value - tol)
        return any(abs(f - value) <= tol or abs(f * 100 - value) <= tol for f in self.floats[i:i + 3]) or any(
            abs(f * 100 - value) <= tol for f in self.floats)

    def __len__(self) -> int:
        return len(self.tokens)


class _OwnHere:
    """``own`` and, exactly as written, the numbers of the values FI itself wrote into one sentence."""

    def __init__(self, own: Any, here: set[str]) -> None:
        self.own, self.here = own, here

    def __contains__(self, token: object) -> bool:
        return token in self.here or token in self.own


def about_the_source(site: "Site", own: Any, filled: bool) -> bool:
    """Whether a sentence that cannot stand without its citation can go whole: it holds no number of the study, or, where FI
    fills the results in (``filled``), it names the sources as what it speaks of ("Neither [2] nor [6] compares five designs
    at 2.5") and holds no value FI filled: a setting typed in it is no result."""
    if not any(n in own_here(own, site.text) for n in _numbers(site.text)):
        return True
    return filled and bool(_NAMES_ITS_OWN_RE.match(site.text)) and not _FI_VALUE_RE.search(site.text) and (
        site.text.split()[0].strip("*_(\"'").lower() in _POINTS_BACK)


def says_who(sentence: str, src: "Source | None") -> bool:
    """Whether ``sentence`` gives its words to an author of ``src`` by name: it opens with the surname ("Rao and Lee show"),
    or the surname leads a group ("as Rao and co-workers report"). "Young's modulus" names no one, and neither does a surname
    the source also writes as a plain word ("White noise was added", by White)."""
    for author in src.authors if src else []:
        name = re.sub(r"[\s,]*\bet al\b\.?", "", str(author)).strip()
        surname = (name.split(",")[0] if "," in name else name).split()[-1:] or [""]
        if re.search(rf"\b{re.escape(surname[0].lower())}\b", src.text):
            continue
        if len(surname[0]) > 1 and surname[0][0].isupper() and re.search(
                rf"^[\s*_(\"']*{re.escape(surname[0])}(?=\s)|\b{re.escape(surname[0])}(?=\s+(?:and\s+(?:co-?workers|colleagues|others)|et\s+al)\b)",
                sentence):
            return True
    return False


def own_here(own: Any, sentence: str) -> Any:
    """The study's own numbers as one sentence is kept or changed: ``own``, and every number inside a value FI filled there
    ("7.90 (250 of 300 trials gave a value)"), whether or not the results list it."""
    here = {n for m in _FI_VALUE_RE.finditer(sentence) for n in _numbers(m.group(1))}
    return _OwnHere(own, here) if here else own


def _has_number(text: str, token: str) -> bool:
    flat = text.replace(",", "")
    return token in flat or (token.startswith("0.") and token[1:] in flat)


#: A capital letter right before a percentage ("B16%"): nobody writes a label so, a PDF set a sign ("~", ">") as that letter.
_SIGN_AS_LETTER_RE = re.compile(r"(?<![^\W_])([A-Z])\d+(?:\.\d+)?\s?%(?!\w)")


def source_numbers(text: str) -> set[str]:
    """The numbers a source states, read as those of a sentence are (:func:`_numbers`): no citation bracket, and no number
    that is part of a name ("batch B12", "PM2.5"). Where the source itself shows, more than once, that its PDF set a sign as
    a letter (:data:`_SIGN_AS_LETTER_RE`), the number after that letter is one it states ("a loss of B3.4 grains")."""
    for letter, times in Counter(_SIGN_AS_LETTER_RE.findall(text)).items():
        if times > 1:
            text = re.sub(rf"(?<![^\W_]){letter}(?=\d)", "~", text)
    return set(_numbers(text))


#: A part of a sentence with fewer content words than this before its bracket names no claim of its own (", [2]" or
#: "and [2]" in a list of citations): the claim before it is its claim too.
_OWN_CLAIM_STEMS = 2


def _citation_brackets(sentence: str) -> list[re.Match[str]]:
    """The brackets of a sentence that are citations, as :func:`find_sites` counts them: not in code or math, not a
    link, not one holding 0 or a year-sized number."""
    spans = [(m.start(), m.end()) for m in _NOT_PROSE_RE.finditer(sentence)]
    out: list[re.Match[str]] = []
    for m in CITE_RE.finditer(sentence):
        if sentence[m.end():m.end() + 1] == "(" or any(a <= m.start() < b for a, b in spans):
            continue
        if any(x.isdigit() and (int(x) == 0 or int(x) >= 1000) for x in labels_in(m.group(1))):
            continue
        out.append(m)
    return out


def own_part(sentence: str, label: str) -> str:
    """The words of ``sentence`` that ``label`` is read against. The one assumption: a bracket closes the part before
    it. A label's part runs from the previous citation bracket (or the sentence start) to its own bracket, joined to the
    part before it while its own has fewer than ``_OWN_CLAIM_STEMS`` content words (a bracket in a list of citations
    shares the claim before it); a label in two brackets is read against both parts; the text after the sentence's last
    bracket is read against every label. The parts cover the whole sentence, so each word and number is still read
    against at least one cited source. A sentence with one bracket is read whole."""
    marks = _citation_brackets(sentence)
    mine = [i for i, m in enumerate(marks) if label in labels_in(m.group(1))]
    if len(marks) < 2 or not mine:
        return sentence
    starts = [0] + [m.end() for m in marks[:-1]]
    parts: list[str] = []
    for i in mine:
        j = i
        while j > 0 and len(_content_stems(CITE_RE.sub(" ", sentence[starts[j]:marks[j].start()]))) < _OWN_CLAIM_STEMS:
            j -= 1
        parts.append(sentence[starts[j]:marks[i].end()])
    return " ".join(parts) + sentence[marks[-1].end():]


def pre_problem(site: Site, label: str, src: Source | None, own_numbers: Any, *, whole_sentence: bool = False) -> str:
    """Why the sentence cannot be backed by this source whatever a reader says, or ``""``. Each rule here only ever adds
    "unsupported"; none can be loosened by a reply. The numbers and snippet rules read the label's own part of the
    sentence (:func:`own_part`), or the whole sentence with ``whole_sentence`` (the fail-safe for a pair the reader did
    not answer)."""
    if src is None:
        return f"[{label}] is not one of the paper's sources"
    if src.retracted:
        return f"[{label}] has been retracted"
    kind = src.kind()
    if kind == "nothing":
        return f"no text of [{label}] was retrieved, so nothing can be quoted from it"
    sentence = site.text if whole_sentence else own_part(site.text, label)
    # A number inside a value FI filled is the study's own; the same number typed beside it is asked of the source.
    own_numbers = own_numbers.own if isinstance(own_numbers, _OwnHere) else own_numbers
    missing = [n for n in _numbers(_FI_VALUE_RE.sub(" ", sentence)) if n not in own_numbers and not _has_number(src.text, n)]
    if missing:
        return (f"the sentence states {', '.join(missing[:4])}, which is neither in the retrieved text of [{label}] "
                f"({kind}) nor among this study's own results")
    if kind in ("title only", "snippet or contents list"):
        known = _content_stems(" ".join([src.title, *src.authors, src.text]))
        said = _content_stems(_NOT_PROSE_RE.sub(" ", CITE_RE.sub(" ", sentence)))
        extra = sorted(said - known)
        if len(extra) >= UNEXPLAINED_STEMS:
            return (f"the retrieved text of [{label}] is only a {kind}; the sentence says more than it shows "
                    f"({', '.join(extra[:6])})")
    return ""


def post_problem(quote: str, src: Source, quote_ok: Callable[[str, str], bool],
                 quote_short: Callable[[str, str], bool] | None = None, min_chars: int = 0) -> str:
    """Why the passage a reader named does not back the sentence: it is not in the source's own text, or (when
    ``quote_short`` says so) it is, but under ``min_chars``, too short to show which passage was meant."""
    if not " ".join((quote or "").split()):
        return "no passage of the retrieved text was named"
    if not quote_ok(quote, src.text):
        if quote_short is not None and quote_short(quote, src.text):
            shown = quote if len(quote) <= 120 else quote[:117] + "..."
            if not min_chars:
                return (f"the passage named ('{shown}') is in the retrieved text of [{src.label}] but too short to show "
                        f"which passage was meant")
            return (f"the passage named ('{shown}') is in the retrieved text of [{src.label}] but has under "
                    f"{min_chars} characters; a passage needs at least {min_chars}")
        return f"the passage named is not in the retrieved text of [{src.label}]"
    return ""


# --- rewriting a sentence's brackets --------------------------------------------------------------------------------


def _bracket_text(labels: list[str]) -> str:
    numbers = sorted({int(x) for x in labels if x.isdigit()})
    out: list[str] = []
    i = 0
    while i < len(numbers):
        j = i
        while j + 1 < len(numbers) and numbers[j + 1] == numbers[j] + 1:
            j += 1
        out += [f"{numbers[i]}–{numbers[j]}"] if j - i >= 2 else [str(n) for n in numbers[i:j + 1]]
        i = j + 1
    return ", ".join(out + sorted({x for x in labels if not x.isdigit()}, key=lambda w: int(w[1:])))


#: What stands between two brackets of one list of citations: "[2], [3]", "[2] and [3]", "[2], or [3]", "[2][3]".
_BETWEEN_BRACKETS_RE = re.compile(r"\s*[,;]?\s*(?:(?:and|or|&)\s*)?")


def rewrite_brackets(sentence: str, *, remove: set[str], add: list[str] | None = None) -> str:
    """``sentence`` with the ``remove`` labels taken out of its brackets (a bracket left empty goes, with the space before
    it, what joined it to the next bracket, and the parentheses that held only citations) and the ``add`` labels put in its last bracket, or before its closing punctuation when none is left."""
    spans = [(m.start(), m.end()) for m in _NOT_PROSE_RE.finditer(sentence)]
    pieces: list[str] = []
    last = 0
    kept: list[tuple[int, int, list[str]]] = []
    for m in CITE_RE.finditer(sentence):
        if sentence[m.end():m.end() + 1] == "(" or any(a <= m.start() < b for a, b in spans):
            continue
        labels = [x for x in labels_in(m.group(1)) if x not in remove]
        kept.append((m.start(), m.end(), labels))
    add = [a for a in (add or []) if a]
    placed = False
    if add and kept:
        a, b, labels = kept[-1]
        kept[-1] = (a, b, labels + [x for x in add if x not in labels])
        placed = True
    runs: list[list[tuple[int, int, list[str]]]] = []  # brackets with nothing but "," ";" "and" "or" between them
    for one in kept:
        if runs and _BETWEEN_BRACKETS_RE.fullmatch(sentence[runs[-1][-1][1]:one[0]]):
            runs[-1].append(one)
        else:
            runs.append([one])
    for run in runs:
        start, stop = run[0][0], run[-1][1]
        left = [i for i, (_a, _b, labels) in enumerate(run) if labels]
        text = ""
        for i in left:
            # the joint before the last bracket stays the run's last one ("[2], [3] or [4]"), the others the one before them
            joint = i if i != left[-1] else len(run) - 1
            text += (sentence[run[joint - 1][1]:run[joint][0]] if text else "") + f"[{_bracket_text(run[i][2])}]"
        if not left:
            if sentence[start - 1:start] == "(" and sentence[stop:stop + 1] == ")":  # "([2], [3])" goes with its parentheses
                start, stop = start - 1, stop + 1
            while start > last and sentence[start - 1] in " \t":
                start -= 1
        pieces += [sentence[last:start], text]
        last = stop
    pieces.append(sentence[last:])
    out = "".join(pieces)
    if add and not placed:
        tail = re.search(r"[.!?]+[\s*_)\]]*$", out)
        cut = tail.start() if tail else len(out)
        out = out[:cut].rstrip() + f" [{_bracket_text(add)}]" + out[cut:]
    return out


# --- the model's replies --------------------------------------------------------------------------------------------


def _json_object(reply: str) -> dict[str, Any]:
    data = _pp._load_json(reply or "")
    return data if isinstance(data, dict) else ({"verdicts": data} if isinstance(data, list) else {})


def parse_verdicts(reply: str, asked: set[str]) -> dict[str, dict[str, Any]]:
    """``{pair id: {"supported": bool, "quote": str, "why": str}}`` for the ids asked about; a reply entry for another id
    or without a yes/no is left out (that pair is asked again, or left unchecked)."""
    out: dict[str, dict[str, Any]] = {}
    for item in _json_object(reply).get("verdicts") or []:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        flag = item.get("supported")
        if isinstance(flag, str):
            flag = {"true": True, "yes": True, "false": False, "no": False}.get(flag.strip().lower())
        if pid in asked and isinstance(flag, bool) and pid not in out:
            out[pid] = {"supported": flag, "quote": " ".join(str(item.get("quote") or "").split()),
                        "why": " ".join(str(item.get("why") or item.get("note") or "").split())[:300]}
    return out


def parse_fixes(reply: str, asked: set[str]) -> dict[str, dict[str, Any]]:
    """``{sentence id: {"action", "source", "quote", "text"}}`` for the sentences asked about, with an action FI knows."""
    out: dict[str, dict[str, Any]] = {}
    for item in _json_object(reply).get("fixes") or []:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or "").strip()
        action = str(item.get("action") or "").strip().lower()
        if sid in asked and action in _ACTIONS and sid not in out:
            src = str(item.get("source") or "").strip().strip("[]")
            out[sid] = {"action": action, "source": src, "quote": " ".join(str(item.get("quote") or "").split()),
                        "text": str(item.get("text") or "").strip()}
    return out


# --- a claim the claim check could not back, read once more --------------------------------------------------------


def second_reading(paper: str, passages: list[str], given: str, sources: dict[str, Source],
                   keyed: Callable[[str], str] = str) -> tuple[str, str, list[str]]:
    """What the reader is asked about a claim the claim check found no support for: ``(the claim's words in the paper, the
    sentence before them, the labels of at most two sources it may rest on)``.

    A claim over sentences with and without a citation is asked by those without (the others are read by the check of the
    citations). The sources: the one the claim check gave (``given``), else one the sentence or the one before it names by
    its author, else the one cited last before it in its paragraph; and the one whose text is nearest to the words.
    ``passages`` are the claim's sentences as ``keyed`` writes a sentence of ``paper``."""
    def flat(text: str) -> str:
        return " ".join(keyed(text).split())

    mine = [p for p in passages if p.strip() and not find_sites(p)] or [p for p in passages if p.strip()]
    text = " ".join(" ".join(mine).split())
    units = _pp.sentence_units(paper)
    at = next((i for i, (a, b, _block) in enumerate(units) if mine and flat(paper[a:b]) == " ".join(mine[0].split())), None)
    before, near = "", []
    if at is not None:
        same = [paper[a:b] for a, b, block in units[:at + 1] if block == units[at][2]]
        before = flat(same[-2]) if len(same) > 1 else ""
        near = next((sites[0].labels for s in reversed(same) if (sites := find_sites(s))), [])
    can = {label: s for label, s in sources.items()
           if s.usable and not s.retracted and s.kind() not in ("nothing", "title only", "library record only")}
    named = [label for label, s in can.items() if says_who(text, s) or says_who(before, s)]
    first = [label for label in (given, *(named if len(named) <= 2 else ()), *near) if label in can][:1]
    nearest = [label for label, _passage in _candidates(text, can, set(), top=2)]
    return text, before, list(dict.fromkeys(first + nearest))[:2]


# --- the check -----------------------------------------------------------------------------------------------------


@dataclass
class Row:
    """What became of one citation: the passage that backs it, or what was done instead."""

    sentence: str
    label: str
    title: str
    kind: str
    status: str  # supported | unchecked | replaced | reworded | citation_dropped | sentence_dropped
    passage: str = ""
    problem: str = ""
    action: str = ""
    new_sentence: str = ""
    new_label: str = ""
    note: str = ""  # what was left in the paper, said plainly (a number no source shows, kept with its citation gone)

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v != ""}


@dataclass
class Result:
    paper: str
    rows: list[Row]
    counts: dict[str, int]
    changed: bool
    judge_failed: bool = False
    # Sentences left in the paper with no citation because the reader found that their source does not say them and no fix
    # could stand, and which hold no result of the study: the claim check that reads the paper after this decides whether
    # they stay.
    unsourced: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.judge_failed and not self.counts.get("unchecked")


def count_rows(rows: list[Row]) -> dict[str, int]:
    c = {"citations": len(rows), "supported": 0, "found_unsupported": 0, "replaced": 0, "reworded": 0,
         "citation_dropped": 0, "sentence_dropped": 0, "clause_dropped": 0, "left_in_place": 0, "unchecked": 0}
    for r in rows:
        if r.status == "supported":
            c["supported"] += 1
        elif r.status == "unchecked":
            c["unchecked"] += 1
        else:
            c["found_unsupported"] += 1
            c[r.status] = c.get(r.status, 0) + 1
            if r.note:
                c["left_in_place"] += 1
    return c


def _bounded(record: dict[str, Any], kind: str, cap: int) -> bool:
    """Whether a call of ``kind`` may still be made: this paper's cap and the quest's cap."""
    return int(record.get(f"{kind}_calls") or 0) < cap and int(record.get("calls_in_quest") or 0) < MAX_CALLS_IN_QUEST


def _spend(record: dict[str, Any], kind: str, save: Callable[[dict[str, Any]], None]) -> None:
    """Count a call in the record and save it BEFORE the call is made: a stop in the middle never asks again for it."""
    record[f"{kind}_calls"] = int(record.get(f"{kind}_calls") or 0) + 1
    record["calls_in_quest"] = int(record.get("calls_in_quest") or 0) + 1
    save(record)


def _best_passage(src: Source, query: str, chars: int = 700) -> tuple[float, str]:
    """The passage of the source's retrieved text most like ``query`` (the lexical ranking the claim check's excerpts
    use) and its score."""
    text = src.text[:200_000]
    chunks = [text[i:i + 1200] for i in range(0, len(text), 1000)] or [text]
    scores = rank_by_relevance(chunks, query)
    i = max(range(len(chunks)), key=lambda k: scores[k])
    return scores[i], chunks[i][:chars]


def _plain(sentence: str) -> str:
    return _NOT_PROSE_RE.sub(" ", CITE_RE.sub(" ", sentence))


def _candidates(sentence: str, sources: dict[str, Source], exclude: set[str], *, top: int = 3) -> list[tuple[str, str]]:
    """The other sources that most look like they say the sentence, as ``(label, best passage)``."""
    best: list[tuple[float, str, str]] = []
    for label, src in sources.items():
        if label in exclude or not src.usable or src.retracted or not src.text.strip():
            continue
        score, passage = _best_passage(src, _plain(sentence))
        if score > 0:
            best.append((score, label, passage))
    best.sort(key=lambda t: -t[0])
    return [(label, passage) for _s, label, passage in best[:top]]


def drop_clause(sentence: str, foreign: list[str], own_numbers: Any) -> str | None:
    """``sentence`` without the one comma- or semicolon-separated clause that holds every number no source shows, when that
    clause is not the first, holds none of the study's own numbers, and something else is left; ``None`` otherwise (the
    sentence is then not cut: a clause cut anywhere else could leave a sentence that does not read)."""
    parts = re.split(r"(?<=[,;])\s+", sentence)
    if len(parts) < 2:
        return None
    hit = [i for i, p in enumerate(parts) if any(n in _numbers(p) for n in foreign)]
    if len(hit) != 1 or hit[0] == 0 or any(n in own_numbers for n in _numbers(parts[hit[0]])):
        return None
    tail = _TAIL_RE.search(sentence)
    out = " ".join(parts[:hit[0]] + parts[hit[0] + 1:]).rstrip(" ,;")
    if not out.strip() or any(n in _numbers(out) for n in foreign):
        return None
    return out if _TAIL_RE.search(out) else out + (tail.group(0) if tail else ".")


def settle(site: Site, labels: set[str], own_numbers: Any, claim_unsupported: bool) -> tuple[str, str, str]:
    """``(action, new text, note)``: the rule that settles a sentence nobody could fix (needs no model). The study's own
    result is never cut out. A plain prose sentence with no result of the study goes when it states a number no source
    shows or the claim check found nothing backing it either. A sentence that carries one of the study's own results keeps
    it: the clause holding the numbers no source shows goes when that can be cut cleanly; otherwise only the citation goes
    and the note says what was left in the paper."""
    numbers = _numbers(site.text)
    own = [n for n in numbers if n in own_numbers]
    foreign = [n for n in numbers if n not in own_numbers]
    plain = rewrite_brackets(site.text, remove=labels)
    if not own and site.kind == "prose" and (foreign or claim_unsupported):
        return "drop_sentence", "", ""
    if own and foreign:
        clause = drop_clause(site.text, foreign, own_numbers)
        if clause:
            return "drop_clause", rewrite_brackets(clause, remove=labels), ""
    left = ""
    if foreign:
        left = f"left in the paper with its citation taken out: {', '.join(foreign[:4])}, which no source shows"
    elif claim_unsupported:
        left = "left in the paper with its citation taken out: the claim check found nothing backing it either"
    return "drop_citation", plain, left


#: Words that point back at the sentence before: a sentence starting with one cannot stand once that sentence is gone.
_POINTS_BACK = frozenset({"neither", "either", "both", "none", "this", "that", "these", "those", "such", "it", "they"})


#: ... but not when what it speaks of follows at once ("Neither [2] nor [3] mixes ...", "None of [2] or [3] shows ...").
_NAMES_ITS_OWN_RE = re.compile(r"[\s*_(\"']*[A-Za-z]+\s+(?:of\s+)?(?=\[)")


#: Words a sentence cannot end on (articles, prepositions, conjunctions, auxiliaries; not "a", which ends sentences as a
#: symbol: "at per-test level a."): a sentence ending on one has lost the
#: noun it was about. The class is closed (it does not grow with the wording of a paper); it is used for the one question
#: a citation taken out leaves, whether the bracket was the object of the sentence ("against the text of [3].").
_CANNOT_END = frozenset("""an the of in on at by for to from with without within into onto over under between among against
    toward towards through during about after before as than via per and or but nor if whether that which who whose whom
    is are was were be been being has have had do does did will would can could may might shall should must not""".split())
_PAIRS = {"neither": "nor", "either": "or", "both": "and"}


def cut_off(sentence: str) -> bool:
    """Whether ``sentence`` ends on a word no sentence ends on, as one does when its citation was the object of the last
    words ("We did not verify it against the text of.")."""
    stripped = sentence.rstrip()
    stripped = re.sub(r"[\s*_)\]\"'.!?:;,]+$", "", stripped)
    last = re.search(r"([A-Za-z]+)$", stripped)
    return bool(last) and last.group(1).lower() in _CANNOT_END and len(stripped) < len(sentence.rstrip())


def without_cut_aside(sentence: str, remove: set[str]) -> str:
    """``sentence`` without each parenthesis that only led to a citation in ``remove``: with that citation gone it would end
    on a word nothing can end on ("(quoted from [9])"), or hold one word ("(see [9])"). One that states a number, or that held no such citation, stays."""
    def cut(m: re.Match[str]) -> str:
        inner = m.group(1)
        if not any(set(labels_in(c.group(1))) & remove for c in CITE_RE.finditer(inner)):
            return m.group(0)
        left = rewrite_brackets(inner, remove=remove)
        last = re.search(r"([A-Za-z]+)[\s*_]*$", left)
        led_only = len(left.split()) < 2 or (last and last.group(1).lower() in _CANNOT_END)  # "see", or "quoted from"
        return "" if led_only and not re.search(r"\d", left) else m.group(0)

    return re.sub(r"[ \t]*\(([^()\n]*)\)", cut, sentence)


def _subject(sentence: str, remove: set[str]) -> tuple[int, int] | None:
    """Where the brackets a sentence opens with stand when they are what it speaks of ("[3] does not measure ...", "[2] and
    [3] do") and every one of them goes; ``None`` otherwise (a bracket before a capital belongs to the sentence before)."""
    start = re.match(r"[\s*_(\"']*", sentence).end()  # type: ignore[union-attr]
    end, m = start, CITE_RE.match(sentence, start)
    while m and labels_in(m.group(1)) and all(x in remove for x in labels_in(m.group(1))):
        end = m.end()
        between = next((k for k in range(end + 1, len(sentence)) if CITE_RE.match(sentence, k)), None)
        m = CITE_RE.match(sentence, between) if between and _BETWEEN_BRACKETS_RE.fullmatch(sentence[end:between]) else None
        if m and not all(x in remove for x in labels_in(m.group(1))):
            return None
    own = re.match(r"\s*\([^()]*\)", sentence[end:])  # "[3] (Rao, 2020) does not ...": the name goes with the bracket
    after = end + (own.end() if own else 0)
    return (start, after) if end > start and re.match(r"[*_]*,?\s+[a-z]", sentence[after:]) else None


def _leads_to(sentence: str, start: int, end: int) -> bool:
    """Whether the word before the bracket at ``start:end`` needs what the bracket names: one that cannot end a clause, or
    the first word of a pair ("neither [1] nor [2]", "both [1] and [2]")."""
    before = re.search(r"([A-Za-z]+)\s+$", sentence[:start])
    word = before.group(1).lower() if before else ""
    return word in _CANNOT_END or bool(
        word in _PAIRS and re.match(rf"\s+{_PAIRS[word]}\b", sentence[end:], re.IGNORECASE))


def object_dropped(sentence: str, remove: set[str]) -> bool:
    """Whether a bracket that goes whole (every label in ``remove``) stands right after a word that cannot end a clause
    ("a contradiction of [3], because", "the statements in [2] and ..."): the bracket was that word's object, so taking it
    out leaves the word with nothing after it. A bracket after a complete clause ("as shown [2], and ...") is not. One the
    sentence is about (:func:`_subject`) leaves its verb with nothing before it."""
    if _subject(sentence, remove):
        return True
    spans = [(m.start(), m.end()) for m in _NOT_PROSE_RE.finditer(sentence)]
    for m in CITE_RE.finditer(sentence):
        if sentence[m.end():m.end() + 1] == "(" or any(a <= m.start() < b for a, b in spans):
            continue
        labels = labels_in(m.group(1))
        if not labels or any(x not in remove for x in labels):
            continue
        if _leads_to(sentence, m.start(), m.end()):
            return True
    return False


#: What a sentence that must stay says where a citation was the object of one of its words ("the model of [3], with ...").
_STAND_IN = "earlier work"


def standing_in(sentence: str, remove: set[str]) -> str:
    """``sentence`` with the ``remove`` labels taken out, and :data:`_STAND_IN` in the place of a list of brackets that goes whole and
    was the object of the word before it (:func:`object_dropped`): "a rounding of the model of earlier work, with ...",
    where the bracket alone taken out left "of the model of, with ...". Of a list that keeps one ("[2] and [3]") the others just go."""
    spans = [(m.start(), m.end()) for m in _NOT_PROSE_RE.finditer(sentence)]
    lists: list[list[re.Match[str]]] = []  # brackets with nothing but "," ";" "and" "or" between them
    for m in CITE_RE.finditer(sentence):
        if sentence[m.end():m.end() + 1] == "(" or any(a <= m.start() < b for a, b in spans) or not labels_in(m.group(1)):
            continue
        if lists and _BETWEEN_BRACKETS_RE.fullmatch(sentence[lists[-1][-1].end():m.start()]):
            lists[-1].append(m)
        else:
            lists.append([m])
    out, last = "", 0
    if first := _subject(sentence, remove):
        out, last = sentence[:first[0]] + _STAND_IN.capitalize(), first[1]
        lists = [one for one in lists if one[0].start() >= last]
    for one in lists:
        if _leads_to(sentence, one[0].start(), one[0].end()) and all(x in remove for m in one for x in labels_in(m.group(1))):
            out, last = out + sentence[last:one[0].start()] + _STAND_IN, one[-1].end()
    return _PAIR_OF_STAND_INS.sub(_one_stand_in, rewrite_brackets(out + sentence[last:], remove=remove))


#: Both halves of a pair ("neither [2] nor [3]") with their stand-ins: one name for the two, which says no more than the
#: pair did ("no earlier work" would speak of all of it).
_PAIR_OF_STAND_INS = re.compile("|".join(rf"\b({a})\s+{_STAND_IN}(?:\s+{b}\s+{_STAND_IN}\b|\b(?!\s+{b}\b))" for a, b in _PAIRS.items()), re.IGNORECASE)


def _one_stand_in(m: re.Match[str]) -> str:
    first = next(g for g in m.groups() if g)
    said = "two earlier works" if first.lower() == "both" else f"{first.lower()} of two earlier works"
    return said[0].upper() + said[1:] if first[0].isupper() else said


def uncut(sentence: str) -> str:
    """``sentence`` without the words it ends on that no sentence ends on (the ones that led to the citation: "above the
    rounded 22 degrees of."), with its end mark; ``""`` when fewer than three words would be left or it still ends on such a
    word."""
    tail = re.search(r"[\s*_)\]\"'.!?:;,]+$", sentence)
    words = re.sub(r"[\s*_)\]\"'.!?:;,]+$", "", sentence).split(" ")
    while words and re.sub(r"[^A-Za-z]", "", words[-1]).lower() in _CANNOT_END:
        words.pop()
    out = " ".join(words).rstrip(" ,;:")
    if len(out.split()) < 3 or cut_off(out + (tail.group(0) if tail else ".")):
        return ""
    return out + (tail.group(0) if tail else ".")


def referrer_end(paper: str, site: Site, gone: tuple[tuple[int, int], ...] | list[tuple[int, int]] = ()) -> tuple[int, str]:
    """``(end, why)`` for a sentence about to be cut out whole: ``(site.end, "")`` when the next sentence of its paragraph
    does not point back at it, ``(end of that sentence, "")`` when the next sentence starts with a word that points back
    ("Neither was run", "This holds...") and has no number and no citation of its own (it goes with it: left alone it
    would refer to nothing; one that starts inside a span of ``gone`` is taken out already, and the one after it is read),
    and ``(-1, why)`` when it points back but carries a number or a citation (then the
    sentence is kept, with only its citation taken out)."""
    end = cited_text_end(paper)
    units = _pp.sentence_units(paper[:end])
    nxt = next(((a, b, blk) for a, b, blk in units if a >= site.end and not any(s <= a < e for s, e in gone)), None)
    cur = next((blk for a, b, blk in units if a <= site.start < b), None)
    if nxt is None or nxt[2] != cur:
        return site.end, ""
    text = paper[nxt[0]:nxt[1]]
    first = re.match(r"[\s*_(\"']*([A-Za-z]+)", text)
    if not first or first.group(1).lower() not in _POINTS_BACK:
        return site.end, ""
    if (own := _NAMES_ITS_OWN_RE.match(text)) and CITE_RE.match(text, own.end()):
        return site.end, ""
    if re.search(r"\d", text) or CITE_RE.search(text):
        return -1, "left in the paper with its citation taken out: the next sentence refers back to it"
    return nxt[1], ""


def _apply(paper: str, edits: list[tuple[int, int, str]]) -> str:
    """The paper with each ``(start, end, replacement)`` made, from the end back so the spans stay true. A sentence cut
    out takes one of the spaces beside it; one inside a longer cut goes with that cut."""
    out = paper
    edits = [e for e in edits if not any(o[0] < e[0] and e[1] <= o[1] for o in edits)]
    for start, stop, text in sorted(edits, key=lambda e: -e[0]):
        if not text:
            if stop < len(out) and out[stop] in " \t":
                stop += 1
            elif start > 0 and out[start - 1] in " \t":
                start -= 1
        out = out[:start] + text + out[stop:]
        if not text:  # a paragraph that was one sentence leaves no empty paragraph behind
            lo, hi = max(0, start - 2), min(len(out), start + 2)
            out = out[:lo] + re.sub(r"\n{3,}", "\n\n", out[lo:hi]) + out[hi:]
    return out


def _shape(text: str) -> tuple[list[str], list[str]]:
    return _pp._shape(text)


async def check_paper(
    paper: str,
    sources: dict[str, Source],
    *,
    own_numbers: Any,
    quote_ok: Callable[[str, str], bool],
    judge: Callable[[str], Awaitable[str]],
    repair: Callable[[str], Awaitable[str]],
    record: dict[str, Any],
    save: Callable[[dict[str, Any]], None],
    judge_prompt: Callable[..., str],
    repair_prompt: Callable[[list[dict[str, Any]]], str],
    claim_unsupported: Callable[[str], bool] = lambda sentence: False,
    quote_short: Callable[[str, str], bool] = lambda quote, text: False,
    quote_min_chars: int = 0,
) -> Result:
    """Check every citation of ``paper`` and fix what is unsupported. See the module text for the steps.

    ``record`` is the check's record on disk (loaded by the caller for this paper, saved through ``save``): it holds the
    calls spent and the replies already had, so a resumed check goes on from them. ``judge`` and ``repair`` each make
    ONE model call and return its text.

    ``quote_short(quote, text)`` says when a passage the reader named is in the source but under the length a passage
    needs. Such a "supported" verdict is not filed: the reader owes a longer copy of the passage, so the pair is held
    (``record["short"]``) and asked once more in the next judge call, within the same cap, with
    ``judge_prompt(chunk, sources, short={pair id: the passage it gave})``. Its second answer is filed whatever it says;
    with no call left, the held verdict is filed, and the passage is refused for its length (:func:`post_problem`, which
    names ``quote_min_chars``). The repair's own quotes are refused for their length the same way, and the reason any of
    its fixes is refused is kept in the record (``record["fixes"][id]["refused"]``)."""
    sites = find_sites(paper)
    if not sites:
        return Result(paper, [], count_rows([]), False)
    by_key = {s.key: s for s in sites}
    pairs: list[tuple[str, Site, str]] = []
    for site in sites:
        for label in site.labels:
            pairs.append((pair_key(site, label), site, label))

    # 1. the rules that need no model, then the reader's judgement of the pairs left.
    problems: dict[str, str] = {}
    for pid, site, label in pairs:
        why = pre_problem(site, label, sources.get(label), own_numbers)
        if why:
            problems[pid] = why
    judged: dict[str, dict[str, Any]] = dict(record.setdefault("judged", {}))
    # pairs whose "supported" came with a passage the source has but too short: asked once more, the passage held here
    short: dict[str, str] = dict(record.get("short") or {})
    to_ask = [(pid, s, lb) for pid, s, lb in pairs if pid not in problems and pid not in judged]
    to_ask.sort(key=lambda t: (t[2].startswith("W"), int(t[2].lstrip("W") or 0)))  # a source's sentences in one call
    judge_failed = False
    cap = max(int(record.get("judge_cap") or 0), -(-len(to_ask) // BATCH_PAIRS) + MAX_JUDGE_CALLS - 1)
    record["judge_cap"] = cap
    while to_ask and _bounded(record, "judge", cap):
        _spend(record, "judge", save)
        chunk, rest = to_ask[:BATCH_PAIRS], to_ask[BATCH_PAIRS:]
        held = {pid: short[pid] for pid, _s, _l in chunk if pid in short}
        try:
            reply = await judge(judge_prompt(chunk, sources, short=held) if held else judge_prompt(chunk, sources))
        except Exception as e:  # noqa: BLE001 -- a check that could not be had leaves the paper as it is, and says so
            record["judge_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            save(record)
            # failed only when a pair is left with no verdict at all: the held ones are filed below (``to_ask`` is still the
            # chunk and the pairs after it here)
            judge_failed = any(pid not in short for pid, _s, _l in to_ask)
            break
        got = parse_verdicts(reply, {pid for pid, _s, _l in chunk})
        for pid, _s, label in chunk:
            v = got.get(pid)
            if v and v["supported"] and pid not in short and quote_short(v["quote"], sources[label].text):
                short[pid] = v["quote"]
                del got[pid]
        judged.update(got)
        record["judged"] = judged
        if short:
            record["short"] = short
        save(record)
        # the pairs a reply left out go to the back, so one that answers nothing cannot keep the others waiting
        to_ask = rest + [c for c in chunk if c[0] not in judged]
    # A held pair with no second answer (no call left, an error, a reply that left it out) keeps its first verdict, which
    # the passage's length refuses below. Filed here only: the record keeps it as held.
    filed = {pid: {"supported": True, "quote": q, "why": ""} for pid, q in short.items() if pid not in judged}
    if filed:
        judged = {**judged, **filed}
    # A pair that passed the rules only because its own part of the sentence was read, and that the reader did not answer
    # (an error, a cap reached), is settled by the reading of the whole sentence: reading parts never leaves it unchecked.
    for pid, site, label in pairs:
        if pid not in problems and pid not in judged:
            why = pre_problem(site, label, sources.get(label), own_numbers, whole_sentence=True)
            if why:
                problems[pid] = why
    for pid, site, label in pairs:
        if pid in problems or pid not in judged:
            continue
        v = judged[pid]
        src = sources[label]
        if not v["supported"]:
            problems[pid] = v.get("why") or f"the reader found no passage of the retrieved text of [{label}] that says it"
        else:
            bad = post_problem(v["quote"], src, quote_ok, quote_short, quote_min_chars)
            if bad:
                problems[pid] = bad
    unchecked = {pid for pid, _s, _l in pairs if pid not in problems and pid not in judged}

    # 2. fix what is unsupported: one repair call for all of it, then the reader looks at the fixes.
    bad_sites: dict[str, list[str]] = {}
    for pid, site, label in pairs:
        if pid in problems:
            bad_sites.setdefault(site.key, []).append(label)
    plans: dict[str, dict[str, Any]] = {}  # sentence key -> {action, text, add, source, quote}
    # Sentences a source may still say, though their citation goes: a call about them failed or left them out, or named a
    # passage FI could not find, which says nothing of the source.
    unsettled = {site.key for pid, site, _lb in pairs
                 if pid in problems and (judge_failed or (judged.get(pid) or {}).get("supported") is not False)}
    if bad_sites and not judge_failed:
        targets = []
        for sk, labels in bad_sites.items():
            site = by_key[sk]
            targets.append({
                "id": sk, "sentence": site.text, "kind": site.kind, "labels": labels,
                "why": {lb: problems[pair_key(site, lb)] for lb in labels},
                "kept": [lb for lb in site.labels if lb not in labels],
                # the passage nearest the sentence, for a cited source the repair is not shown whole
                "cited": [(lb, _best_passage(sources[lb], _plain(site.text))[1]) for lb in labels
                          if lb in sources and sources[lb].text.strip() and not sources[lb].whole()],
                "others": _candidates(site.text, sources, set(site.labels)),
            })
        fixes = dict(record.get("fixes") or {})
        if not all(t["id"] in fixes for t in targets) and _bounded(record, "repair", MAX_REPAIR_CALLS):
            _spend(record, "repair", save)
            try:
                fixes.update(parse_fixes(await repair(repair_prompt(targets)), {t["id"] for t in targets}))
            except Exception as e:  # noqa: BLE001 -- the rules below settle every sentence the reply did not
                record["repair_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            record["fixes"] = fixes
            save(record)
        refused = False
        for t in targets:
            site = by_key[t["id"]]
            f = fixes.get(t["id"])
            if not f or (f.get("quote") and f.get("source") in sources and post_problem(f["quote"], sources[f["source"]], quote_ok)):
                unsettled.add(site.key)
            plan, why = _judge_fix(site, t, fixes.get(t["id"]), sources, own_here(own_numbers, site.text), quote_ok, quote_short,
                                   quote_min_chars, filled=bool(_FI_VALUE_RE.search(paper)))
            if plan:
                plans[site.key] = plan
            elif why and fixes[t["id"]].get("refused") != why:
                # why the fix the repair offered was not applied, for a reader of the record (the rule then settles it)
                fixes[t["id"]] = {**fixes[t["id"]], "refused": why}
                refused = True
        if refused:
            record["fixes"] = fixes
            save(record)
    # What the repair proposed, read once more by the reader before it stands.
    proposed = {sk: p for sk, p in plans.items() if p["action"] in ("cite_other", "reword")}
    if proposed:
        confirm: list[tuple[str, Site, str]] = []
        for sk, p in proposed.items():
            new_site = Site(0, 0, p["text"], labels_in_text(p["text"]), by_key[sk].kind)
            p["site"] = new_site
            for lb in new_site.labels:
                confirm.append((f"{sk}>{lb}", new_site, lb))
        verified = dict(record.get("verified") or {})
        ask = [c for c in confirm if c[0] not in verified]
        if ask and _bounded(record, "verify", MAX_VERIFY_CALLS):
            _spend(record, "verify", save)
            try:
                verified.update(parse_verdicts(await judge(judge_prompt(ask, sources)), {c[0] for c in ask}))
            except Exception as e:  # noqa: BLE001 -- an unconfirmed fix is not kept
                record["verify_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            record["verified"] = verified
            save(record)
        for sk, p in list(proposed.items()):
            ok = True
            for lb in p["site"].labels:
                v = verified.get(f"{sk}>{lb}")
                if not v or not v["supported"] or post_problem(v["quote"], sources[lb], quote_ok):
                    ok = False
                if not v or (v["supported"] and post_problem(v["quote"], sources[lb], quote_ok)):
                    unsettled.add(sk)
            if not ok:
                plans.pop(sk, None)

    # 3. the paper as it is delivered, and the ledger of what became of each citation. Each edit is checked on its own: one
    # that would change a heading or a figure link is settled by the rule that needs no model instead; the others stand.
    rows: list[Row] = []
    edits: list[tuple[int, int, str]] = []
    base_shape = _shape(paper[:cited_text_end(paper)])
    filled = bool(_FI_VALUE_RE.search(paper))

    def keeps_shape(site: Site, text: str) -> bool:
        done = _apply(paper, [(site.start, site.end, text)])
        return _shape(done[:cited_text_end(done)]) == base_shape

    # From the last sentence to the first: one that refers back to the sentence before it may itself be gone by then.
    gone: list[tuple[int, int]] = []
    unsourced: list[str] = []
    for sk, labels in sorted(bad_sites.items(), key=lambda one: -by_key[one[0]].start):
        site = by_key[sk]
        plan = plans.get(sk)
        fell_back = plan is None
        note = ""
        if plan is None:
            plan = {}
        else:
            new_text = "" if plan["action"] == "drop_sentence" else (
                plan["text"] if plan["action"] in ("cite_other", "reword") else rewrite_brackets(site.text, remove=set(labels)))
            if not keeps_shape(site, new_text):
                plan, fell_back = {}, True
        if fell_back:
            action, new_text, note = settle(site, set(labels), own_here(own_numbers, site.text), claim_unsupported(site.text))
            if not keeps_shape(site, new_text):
                action, new_text = "drop_citation", rewrite_brackets(site.text, remove=set(labels))
                note = note or "left in the paper with its citation taken out: removing more would change a heading or a figure"
            plan = {"action": action, "text": ""}
        elif plan["action"] == "drop_sentence":
            new_text = ""
        elif plan["action"] in ("cite_other", "reword"):
            new_text = plan["text"]
        else:
            new_text = rewrite_brackets(site.text, remove=set(labels))
        aside = without_cut_aside(site.text, set(labels)) if new_text and plan.get("action") == "drop_citation" else site.text
        whole = rewrite_brackets(aside, remove=set(labels)) if aside != site.text else ""
        if whole and not cut_off(whole) and not object_dropped(aside, set(labels)) and keeps_shape(site, whole):
            new_text = whole
            note = note or "the words in parentheses that led to the citation were taken out with it"
        elif (new_text and plan.get("action") in ("drop_citation", "drop_clause") and not cut_off(new_text)
                and object_dropped(site.text, set(labels))):
            # The citation was the object of a word in the middle of the sentence ("a contradiction of [3], because"):
            # without it that word hangs, and no word can be taken out to mend it, so the sentence goes whole when it holds
            # no result of the study.
            if (site.kind in ("prose", "list") and about_the_source(site, own_numbers, filled)
                    and keeps_shape(site, "")):
                plan, new_text = {"action": "drop_sentence", "text": ""}, ""
                note = note or "the sentence was about the source itself and could not stand without it"
            elif (standing := standing_in(site.text, set(labels))) != new_text and keeps_shape(site, standing):
                new_text = standing
                note = note or f"left in the paper with \"{_STAND_IN}\" in the place of its citation: it states a result of the study"
            else:
                note = note or "left in the paper with its citation taken out: a word in the sentence now has nothing after it"
        elif (new_text and plan.get("action") in ("drop_citation", "drop_clause") and cut_off(new_text)
                and cut_off(site.text) is False):
            # The citation was the object of the sentence's last words: without it the sentence stops mid-phrase and
            # cannot be repaired by taking a word out, so it goes whole when it holds no result of the study.
            if (site.kind in ("prose", "list") and about_the_source(site, own_numbers, filled)
                    and keeps_shape(site, "")):
                plan, new_text = {"action": "drop_sentence", "text": ""}, ""
                note = note or "the sentence was about the source itself and could not stand without it"
            elif (whole := uncut(new_text)):
                new_text = whole  # the hanging words go with the citation they led to: a whole sentence stays
                note = note or "the words that led to the citation were taken out with it"
            else:
                note = note or "left in the paper with its citation taken out: the sentence now ends cut off"
        elif (new_text and plan.get("action") in ("drop_citation", "drop_clause") and site.kind in ("prose", "list")
                and not set(labels_in_text(new_text)) and any(says_who(site.text, sources.get(lb)) for lb in labels)
                and about_the_source(site, own_numbers, filled) and keeps_shape(site, "")):
            # "Rao and co-workers report that ..." names whose words they are: with the source gone from the sentence and
            # the reference list, a reader has nobody to look up.
            plan, new_text = {"action": "drop_sentence", "text": ""}, ""
            note = note or "the sentence gave its words to an author whose work it no longer cites"
        cut_end = site.end
        if not new_text:
            cut_end, why = referrer_end(paper, site, gone)
            if cut_end < 0:  # something refers back to the sentence and cannot go with it: only its citation goes
                cut_end, new_text = site.end, standing_in(site.text, set(labels))
                plan, note = {"action": "drop_citation", "text": ""}, note or why
            elif cut_end > site.end:
                note = note or "the next sentence, which referred back to it, was taken out with it"
        if not new_text:
            gone.append((site.start, cut_end))
        elif (fell_back and plan["action"] == "drop_citation" and site.kind == "prose" and not labels_in_text(new_text)
                and sk not in unsettled
                and not any(n in own_here(own_numbers, site.text) for n in _numbers(site.text))
                and keeps_shape(site, "") and referrer_end(paper, site, gone) == (site.end, "")):
            unsourced.append(" ".join(new_text.split()))
        edits.append((site.start, cut_end, new_text))
        plan.update(final=new_text, fell_back=fell_back, note=note)
        plans[sk] = plan
    new_paper = _apply(paper, edits) if edits else paper
    status_of = {"cite_other": "replaced", "reword": "reworded", "drop_citation": "citation_dropped",
                 "drop_sentence": "sentence_dropped", "drop_clause": "clause_dropped"}
    for pid, site, label in pairs:
        src = sources.get(label)
        title = src.title if src else ""
        kind = src.kind() if src else "nothing"
        if pid in problems:
            plan = plans.get(site.key, {"action": "drop_citation", "final": ""})
            rows.append(Row(site.text, label, title, kind, status_of[plan["action"]], problem=problems[pid],
                            action=plan["action"], new_sentence=plan.get("final", ""), note=plan.get("note", ""),
                            new_label=str(plan.get("source") or "") if plan["action"] == "cite_other" else ""))
        elif pid in unchecked:
            rows.append(Row(site.text, label, title, kind, "unchecked",
                            problem=record.get("judge_error") or "the reader gave no verdict"))
        else:
            rows.append(Row(site.text, label, title, kind, "supported", passage=judged[pid]["quote"]))
    for sk, plan in plans.items():
        if plan["action"] in ("cite_other", "reword") and not plan.get("fell_back"):
            for lb in plan["site"].labels:
                v = (record.get("verified") or {}).get(f"{sk}>{lb}", {})
                if lb == plan.get("source") or plan["action"] == "reword":
                    src = sources[lb]
                    rows.append(Row(plan["final"], lb, src.title, src.kind(), "supported", passage=v.get("quote", ""),
                                    action=f"added by {plan['action']}"))
    return Result(new_paper, rows, count_rows([r for r in rows if not r.action.startswith("added")]),
                  new_paper != paper, judge_failed, unsourced)


def rests_on_nothing(claims: list[dict[str, Any]], unsourced: list[str], keyed: Callable[[str], str] = str) -> list[dict[str, Any]]:
    """``claims`` (the claim check's, read after this check) with fault ``no_source`` on those about a sentence of
    ``unsourced`` (:attr:`Result.unsourced`) that the second reading found in none of the sources it was asked about
    (``not_said``), so the sentence is not delivered as a bare statement. Before this check the claim check leaves every
    cited sentence to it, so only the reading after it can say so. A sentence goes whole, so it stays when any claim about
    it is something else: backed, about what the study itself did, or never answered by that reading."""
    bare = {" ".join(keyed(s).split()) for s in unsourced}
    said = [{" ".join(str(w.get("passage") or "").split()) for w in c.get("where") or [] if isinstance(w, dict)} - {""}
            for c in claims]
    nothing = [bool(c.get("not_said")) and c.get("basis") == "unsupported" and c.get("fault") in ("wording", None)
               and c.get("about") != "study" for c in claims]
    bare -= {s for passages, none in zip(said, nothing) if not none for s in passages}
    return [{**c, "fault": "no_source"} if none and passages and passages <= bare else c
            for c, passages, none in zip(claims, said, nothing)]


def labels_in_text(sentence: str) -> list[str]:
    """The labels a sentence cites (outside code and math)."""
    spans = [(m.start(), m.end()) for m in _NOT_PROSE_RE.finditer(sentence)]
    out: list[str] = []
    for m in CITE_RE.finditer(sentence):
        if sentence[m.end():m.end() + 1] == "(" or any(a <= m.start() < b for a, b in spans):
            continue
        out += [x for x in labels_in(m.group(1)) if x not in out]
    return out


def _validate_fix(
    site: Site, target: dict[str, Any], fix: dict[str, Any] | None, sources: dict[str, Source],
    own_numbers: Any, quote_ok: Callable[[str, str], bool],
) -> dict[str, Any] | None:
    """The fix as a plan the check can apply, or ``None`` when the reply gave none or it breaks a rule (then the
    sentence is settled by :func:`fallback`). Every source a new sentence cites passes the rules that need no model."""
    return _judge_fix(site, target, fix, sources, own_numbers, quote_ok)[0]


def _judge_fix(
    site: Site, target: dict[str, Any], fix: dict[str, Any] | None, sources: dict[str, Source],
    own_numbers: Any, quote_ok: Callable[[str, str], bool],
    quote_short: Callable[[str, str], bool] | None = None, min_chars: int = 0, filled: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """:func:`_validate_fix`, with the reason a fix the reply gave is refused (``""`` when it stands or none was given).
    ``filled``: FI fills in every result of this paper itself, so a number typed beside its values is no result."""
    if not fix:
        return None, ""
    action = fix["action"]
    if action in ("drop_citation", "drop_sentence"):
        if action == "drop_sentence" and site.kind != "prose":
            return {"action": "drop_citation", "text": ""}, ""
        if action == "drop_sentence" and any(n in own_numbers for n in _numbers(site.text)):
            # a sentence that carries one of the study's own results is never dropped: settled by rule
            return None, "the sentence carries a result of the study, so it is not dropped"
        return {"action": action, "text": ""}, ""
    bad = set(target["labels"])
    if action == "cite_other":
        label = fix["source"]
        src = sources.get(label)
        if src is None or label in bad or not src.usable:
            return None, f"[{label}] is not a source the citation can be moved to"
        why = post_problem(fix["quote"], src, quote_ok, quote_short, min_chars)
        if why:
            return None, why
        new = rewrite_brackets(site.text, remove=bad, add=[label])
        probe = Site(0, 0, new, labels_in_text(new), site.kind)
        why = pre_problem(probe, label, src, own_numbers)
        if why:
            return None, why
        if _numbers(new) != _numbers(site.text):
            return None, "moving the citation changed the numbers of the sentence"
        return {"action": action, "text": new, "source": label}, ""
    # reword: a new sentence that cites only sources it may
    new = " ".join(fix["text"].split())
    if not new or "\n" in fix["text"].strip() or new == " ".join(site.text.split()):
        return None, "the new wording is empty, more than one line, or the same sentence"
    # The study's own results in the sentence are kept exactly, and none is added: a new wording may not change a result.
    # Where FI fills the results in, they are the values in its marks: a number typed beside them is said of the source
    # ("38 nm in water [2]"), though the study runs at the same one, and taking it out is what the fix is for.
    results = _numbers(" ".join(m.group(1) for m in _FI_VALUE_RE.finditer(site.text))) if filled else [
        n for n in _numbers(site.text) if n in own_numbers]
    before, new_numbers = set(_numbers(site.text)), _numbers(new)
    # What the new wording may say of a source: every number of the retrieved text it cites ("a clip with a 70 nm target
    # [8]"), though the study runs at one of them too.
    said = {n for lb in labels_in_text(new) if lb in sources for n in source_numbers(sources[lb].text)} if filled else set()
    if (not set(results) <= set(new_numbers)
            or any(n in own_numbers and n not in (before if filled else results) and n not in said for n in new_numbers)):
        return None, "the new wording changes a result of the study"
    # The sentence's own sources, the ones it was wrong about included (the reader looks at every new wording against each
    # source it cites before it stands), and the one the fix names.
    allowed = set(target["kept"]) | bad | ({fix["source"]} if fix["source"] else set())
    cited = labels_in_text(new)
    if any(lb not in allowed for lb in cited):
        return None, "the new wording cites a source it may not"
    for lb in cited:
        src = sources.get(lb)
        if src is None:
            return None, "the new wording cites a source it may not"
        probe = Site(0, 0, new, cited, site.kind)
        why = pre_problem(probe, lb, src, own_numbers)
        if why:
            return None, why
    if fix["source"] and fix["source"] in cited:
        src = sources[fix["source"]]
        why = post_problem(fix["quote"], src, quote_ok, quote_short, min_chars)
        if why:
            return None, why
    return {"action": action, "text": new, "source": fix["source"]}, ""


# --- the record and the ledger --------------------------------------------------------------------------------------


def paper_hash(paper: str) -> str:
    return hashlib.sha256(paper.encode("utf-8", errors="replace")).hexdigest()


def new_record(paper: str, previous: dict[str, Any] | None) -> dict[str, Any]:
    """The record for a paper: its own counts, on top of the quest's total (the calls a different paper already spent)."""
    return {"paper_sha": paper_hash(paper), "judge_calls": 0, "repair_calls": 0, "verify_calls": 0,
            "calls_in_quest": int((previous or {}).get("calls_in_quest") or 0)}


def ledger(result: Result, *, reader: str, same_model: bool | None) -> dict[str, Any]:
    return {"counts": result.counts, "reader": reader, "reader_is_writer": same_model,
            "judge_failed": result.judge_failed, "citations": [r.as_dict() for r in result.rows]}


def renumber_text(text: str, mapping: dict[int, int]) -> str:
    """``text`` with the source numbers in its brackets changed by ``mapping`` (old number to new); web-page labels and a
    number the map does not name stay as they are."""
    spans = [(m.start(), m.end()) for m in _NOT_PROSE_RE.finditer(text)]

    def one(m: re.Match[str]) -> str:
        if text[m.end():m.end() + 1] == "(" or any(a <= m.start() < b for a, b in spans):
            return m.group(0)
        labels = [str(mapping.get(int(x), x)) if x.isdigit() else x for x in labels_in(m.group(1))]
        return f"[{_bracket_text(labels)}]"

    return CITE_RE.sub(one, text)


def relabel_ledger(data: dict[str, Any], mapping: dict[int, int]) -> dict[str, Any]:
    """The ledger of the check with its citations named by the numbers of the paper as it is delivered. The check judges
    the paper under the numbers it had; the sources are then numbered again (those no longer cited go, the rest close
    up), so a ledger left as judged would call one source by one number and the paper by another. A citation that
    stands (backed, or put in by the check) is shown with its sentence and number as delivered; one that was fixed is
    named ``was N`` with the sentence as it was before the fix, and what it became is shown with the new numbers."""
    rows: list[dict[str, Any]] = []
    for r in data.get("citations") or []:
        r = dict(r)
        stands = r.get("status") == "supported" or str(r.get("action") or "").startswith("added")
        label = str(r.get("label") or "")
        if stands:
            r["sentence"] = renumber_text(str(r.get("sentence") or ""), mapping)
            if label.isdigit():
                r["label"] = str(mapping.get(int(label), label))
        else:
            if label.isdigit():
                r["label"] = f"was {label}"
            if r.get("new_sentence"):
                r["new_sentence"] = renumber_text(str(r["new_sentence"]), mapping)
            nl = str(r.get("new_label") or "")
            if nl.isdigit():
                r["new_label"] = str(mapping.get(int(nl), nl))
        rows.append(r)
    return {**data, "citations": rows}


def render_md(data: dict[str, Any]) -> str:
    c = data.get("counts") or {}
    lines = ["# Citations", "",
             f"{c.get('citations', 0)} citation(s) in the final text: {c.get('supported', 0)} backed by a passage of the "
             f"retrieved text as written, {c.get('found_unsupported', 0)} found unsupported and fixed "
             f"({c.get('replaced', 0)} cited to another source, {c.get('reworded', 0)} reworded, "
             f"{c.get('citation_dropped', 0)} citation dropped, {c.get('sentence_dropped', 0)} sentence dropped)"
             + (f", {c.get('unchecked')} could not be checked" if c.get("unchecked") else "") + ".", ""]
    if data.get("reader_is_writer"):
        lines += [f"Read by {data.get('reader')}, the model that wrote the paper: a self-review.", ""]
    elif data.get("reader"):
        lines += [f"Read by {data.get('reader')}.", ""]
    for r in data.get("citations") or []:
        if str(r.get("action") or "").startswith("added"):
            lines.append(f"- [{r['label']}] now cites: {r['sentence']} -- passage: \"{r.get('passage', '')}\"")
            continue
        head = f"- [{r['label']}] {r.get('title', '')} ({r.get('kind', '')}): {r['sentence']}"
        if r["status"] == "supported":
            lines.append(f"{head}\n  - supported -- passage: \"{r.get('passage', '')}\"")
        elif r["status"] == "unchecked":
            lines.append(f"{head}\n  - not checked: {r.get('problem', '')}")
        else:
            lines.append(f"{head}\n  - {r['status'].replace('_', ' ')}: {r.get('problem', '')}"
                         + (f" -- now: {r['new_sentence']}" if r.get("new_sentence") else "")
                         + (f"\n  - note: {r['note']}" if r.get("note") else ""))
    return "\n".join(lines) + "\n"


def dump(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n"
