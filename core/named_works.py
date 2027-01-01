"""The works a commission names that its sources cite, so the paper can cite them too.

A commission often credits a fact to a work it does not supply ("control at two outlets is due to Hill and Moore"). FI
searches for no paper, so such a work was never in the study's literature and the paper either left the credit out or could
not give it. The commission's own sources usually list the work, with its DOI: :func:`entries_for` reads the DOIs in their
reference lists, asks Crossref what each one is (the identifier lookup the retraction check already makes; not a search),
and keeps the works whose authors the commission's words name (:func:`names_it`). Each becomes one more entry of the
literature: what Crossref says it is, and the sentences in which the supplied source speaks of it. FI has not read the work
and the entry says so. Nothing here raises, and nothing is guessed: a work with no DOI in a source, one Crossref does not
answer for, one of several the same words of the commission name, and one about which no sentence of a source can be
shown (a numbered citation "[12]" says nothing of whom it cites) are left out. At most 200 DOIs are asked, within 90 s.

:func:`fill_in` says what each paper a person supplied is: one with an identifier but no authors, year or journal gets them
from its record, and a file that came with only its name is identified from what its text prints at its start, an identifier
or a title, and only by a record whose title and first author are really printed there (:func:`shown_in`).
:func:`record_entries` asks for the works a commission gives by their library record alone (no text): the paper may say who
introduced or studied what such a work's title names, and when, and what a supplied source that lists the work says of it.
"""
from __future__ import annotations

import asyncio
import html
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

import httpx

from . import retractions as _retractions

OPEN_LIBRARY = "https://openlibrary.org/search.json"
SOURCE = "named_in_commission"
#: A work the commission gives by its library record alone.
RECORD = "library_record"
#: The works FI has not read: what is held of one is another source's words about it, or its library record.
UNREAD = frozenset({SOURCE, RECORD})
_HEADING_RE = re.compile(r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?[ \t]*(?:\d+\.?[ \t]+)?"
                         r"(?:references|bibliography|literature cited|works cited)[ \t]*(?:\*\*|__)?[ \t]*$")
_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>,;]+")
_YEAR_RE = re.compile(r"^(?:1[6-9]|20)\d\d$")
_FIELDS = "DOI,title,subtitle,author,issued,container-title,short-container-title,publisher,type"
#: How many sentences of a source about one work its entry holds, and how far one may run.
_MAX_SENTENCES, _MAX_SENTENCE = 4, 500
#: Words that may stand between two authors' names besides "and": their given names or initials.
_BETWEEN = 2
#: At most this many DOIs of a study's sources are asked of Crossref (in the order the sources list them).
MAX_DOIS = 200
#: The whole lookup stops after this many seconds; past it nothing is added.
LOOKUP_SECONDS = 90
#: How many identifiers of supplied sources are asked of doi.org at the same time.
_AT_ONCE = 6
_JOINERS = frozenset({"and", "und", "et"})


def _fold(text: Any) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(text or "")) if not unicodedata.combining(c)).lower()


def _words(text: Any) -> list[str]:
    return re.findall(r"[^\W_]+", _fold(text))


def _split_references(text: str) -> tuple[str, str]:
    """``(the text before the reference list, the list)`` at the last heading of one; the list empty when there is none."""
    found = list(_HEADING_RE.finditer(text))
    return (text[:found[-1].start()], text[found[-1].end():]) if found else (text, "")


def listed_dois(text: str) -> list[str]:
    """The DOIs in the reference list of a source's full text, in its order."""
    _body, refs = _split_references(text)
    out = [_retractions.normalize_doi(d.rstrip(".)]")) for d in _DOI_RE.findall(refs)]
    return list(dict.fromkeys(d for d in out if d))


def name_stretches(text: str, families: list[str], year: str) -> list[tuple[int, int]]:
    """The ``(start, end)`` stretches of ``text`` that name the work of ``families`` (its authors' family names) and ``year``:
    two or three authors, all of them one after another; more, the first with "et al." and the year, or all; one, the name
    with the year. A year written straight after the names must be the work's, names that stand in a longer list of names are
    not it ("Hill, Moore and Reed" is no work of Moore and Reed), and what stands between two authors' names besides "and"
    must look like given names or initials (a capital letter), so "Hill worked with Moore in 2011" names no work."""
    marks = list(re.finditer(r"[^\W_]+", text))
    words = [_fold(m.group()) for m in marks]
    fams = [_words(f) for f in families]
    out: list[tuple[int, int]] = []
    if not fams or not all(fams):
        return out

    def at(i: int, name: list[str]) -> bool:
        return words[i:i + len(name)] == name

    def year_at(i: int, reach: int) -> int:
        return next((k for k in range(i, min(i + reach, len(words))) if _YEAR_RE.match(words[k])), -1)

    def alone(i: int, end: int) -> bool:
        before = re.search(r"[A-Z][\w.'-]*(?:,\s*(?:and\s+|&\s*)?|\s+and\s+|\s*&\s*)(?:[A-Z][\w.'-]*\s+){0,2}$", text[:marks[i].start()])
        after = re.match(r"(?:,\s*(?:and\s+|&\s*)?|\s+and\s+|\s*&\s*)[A-Z]", text[marks[end - 1].end():])
        return before is None and after is None

    for i in range(len(words)):
        if not at(i, fams[0]):
            continue
        end = i + len(fams[0])
        if len(fams) == 1:
            k = year_at(end, 2)
            if year and k >= 0 and words[k] == year:
                out.append((marks[i].start(), marks[k].end()))
            continue
        if words[end:end + 2] == ["et", "al"] and len(fams) > 2:
            k = year_at(end + 2, 12)
            if year and k >= 0 and words[k] == year:
                out.append((marks[i].start(), marks[k].end()))
            continue
        for name in fams[1:]:
            j, passed = end, 0
            while j < len(words) and not at(j, name) and passed <= _BETWEEN:
                if words[j] not in _JOINERS:
                    if not marks[j].group()[0].isupper():
                        passed = _BETWEEN + 1  # not a given name or an initial
                        break
                    passed += 1
                j += 1
            if not at(j, name) or passed > _BETWEEN:
                break
            end = j + len(name)
        else:
            k = year_at(end, 2)
            if (k < 0 or words[k] == year) and alone(i, end):
                out.append((marks[i].start(), marks[k if k >= 0 else end - 1].end()))
    return out


def names_it(text: str, families: list[str], year: str) -> bool:
    """Whether ``text`` names the work of ``families`` and ``year`` (see :func:`name_stretches`)."""
    return bool(name_stretches(text, families, year))


def _same_shape(families: list[str], other: list[str]) -> bool:
    """Whether a sentence that cites a work of ``families`` by its first author could as well cite one of ``other``."""
    if len(families) != len(other):
        return len(families) > 2 and len(other) > 2
    return len(families) != 2 or _fold(families[1]) == _fold(other[1])


def sentences_about(text: str, families: list[str], year: str, others: list[dict[str, Any]] | None = None) -> list[str]:
    """The sentences before a source's reference list that cite THIS work: with one author, the name and the year; with two,
    the second author's name stands between the first and the year; with more, "et al." does, or all the names (four at
    most). A year may carry a letter ("2011a"), but when ``others`` (every record Crossref returned, with ``families`` and
    ``year``) hold another work of the same first author and year and the same shape of citation, the sentences cannot be
    told apart and none is returned."""
    body = " ".join(_split_references(text)[0].split())
    out: list[str] = []
    if not families or not year:
        return out
    first = _fold(families[0])
    for o in others or []:
        if str(o.get("year")) == year and o.get("families") and _fold(o["families"][0]) == first \
                and _same_shape(families, [str(f) for f in o["families"]]):
            return out
    sep = r"(?:,?\s+(?:and|&|und|et)\s+|,\s*|\s*&\s*)"
    name = lambda f: r"\b" + re.escape(f) + r"\b"  # noqa: E731
    head = name(families[0])
    if len(families) == 1:
        tail = r"(?:'s)?[\s,(\[]*"
    elif len(families) == 2:
        tail = sep + name(families[1]) + r"(?:'s)?[\s,(\[]*"
    else:
        tail = r"\s+et\s+al\.?[\s,(\[]*"
        if len(families) <= 4:
            tail = "(?:" + tail + "|" + "".join(sep + name(f) for f in families[1:]) + r"[\s,(\[]*)"
    cited = re.compile(head + tail + re.escape(year) + r"[a-z]?(?![\w])")
    for m in cited.finditer(body):
        start = 0
        for stop in re.finditer(r"(?<!\bal)(?<!\b[A-Z])[.?!]\s+(?=[A-Z])", body[:m.start() + 1]):
            start = stop.end()
        after = re.compile(r"(?<!\bal)(?<!\b[A-Z])[.?!](?=\s+[A-Z]|$)").search(body, m.end())
        sentence = body[start:after.end() if after else m.end() + 200].strip()
        if len(sentence) <= _MAX_SENTENCE and sentence not in out:
            out.append(sentence)
        if len(out) == _MAX_SENTENCES:
            break
    return out


def reference_note(ref: dict[str, Any]) -> str:
    """What a paper's reference list adds after a work FI has not read, with the source it knows the work through when there
    is one. Empty for any other source."""
    if ref.get("source") == RECORD:
        return " (not read for this study)"
    through = " and ".join(f'"{t}"' for t in ref.get("listed_in") or [] if t) if ref.get("source") == SOURCE else ""
    return f" (known here only through {through}; not read for this study)" if through else ""


def _record(item: dict[str, Any]) -> dict[str, Any] | None:
    """What Crossref's ``item`` says of a work, or ``None`` when it has no title or no author's name."""
    title = " ".join(str(next(iter(item.get("title") or []), "")).split())
    authors = [a for a in item.get("author") or [] if isinstance(a, dict) and str(a.get("family") or "").strip()]
    parts = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
    if not title or not authors:
        return None
    return {"title": title, "families": [str(a["family"]).strip() for a in authors],
            "authors": [" ".join(x for x in (str(a.get("given") or "").strip(), str(a["family"]).strip()) if x) for a in authors],
            "year": str(parts[0]) if parts and parts[0] else "",
            "venue": str(next(iter(item.get("container-title") or []), "")).strip(),
            "doi": _retractions.normalize_doi(item.get("DOI"))}


def _same_title(a: Any, b: Any) -> bool:
    """Whether two titles of one identifier are one work's: three quarters of their words are shared in the same order (a
    preprint's title changes a little between its versions), or one is the start of the other (a subtitle left out)."""
    x, y = (_words(re.sub(r"<[^>]+>", "", str(t or ""))) for t in (a, b))
    short, long = sorted((x, y), key=len)
    return bool(short) and (4 * len(set(x) & set(y)) >= 3 * len(set(x) | set(y)) and SequenceMatcher(None, x, y, False).ratio() >= 0.75
                            or (len(short) >= 4 and long[:len(short)] == short))


def _identifier(meta: dict[str, Any]) -> str:
    """The DOI of a source by its own record: the one it has, or the one arXiv registers for its arXiv id."""
    arxiv = re.sub(r"v\d+$", "", str(meta.get("arxiv_id") or "").strip())
    return _retractions.normalize_doi(meta.get("doi")) or (_retractions.normalize_doi(f"10.48550/arXiv.{arxiv}") if arxiv else "")


def _cited_from(csl: dict[str, Any]) -> dict[str, Any]:
    """The title, authors, year and journal of a CSL record, each left out when the record does not give it in full: an
    author without a name would make the list read as complete, so then no author is given. Any shape is read."""
    def text(v: Any) -> str:
        v = next(iter(v), "") if isinstance(v, list) else v
        return " ".join(html.unescape(v).split()) if isinstance(v, str) else ""

    def name(a: Any) -> str:
        a = a if isinstance(a, dict) else {}
        whole = " ".join(x for x in (text(a.get("given")), text(a.get("non-dropping-particle")), text(a.get("family"))) if x)
        return whole if text(a.get("family")) else text(a.get("literal")) or text(a.get("name"))

    given = csl.get("author")
    authors = [name(a) for a in given] if isinstance(given, list) else []
    issued = csl.get("issued")
    parts = issued.get("date-parts") if isinstance(issued, dict) else issued
    while isinstance(parts, list) and parts:
        parts = parts[0]
    year = re.match(r"\s*((?:1[6-9]|20)\d\d)(?!\d)", str(parts))
    venue = text(csl.get("container-title"))
    return {"title": text(csl.get("title")), "authors": authors if authors and all(authors) else [],
            "year": year.group(1) if year else "",
            "venue": "" if venue.lower() in ("arxiv", "none") else venue}  # an arXiv id is printed as one


async def _answers(dois: list[str], transport: httpx.AsyncBaseTransport | None) -> dict[str, tuple[dict[str, Any], str]] | None:
    """The record of each of the first :data:`MAX_DOIS` identifiers, or why there is none; ``None`` past
    :data:`LOOKUP_SECONDS`. Crossref is asked for all of them in one request (asked one by one, several at a time, it refuses
    some), then doi.org for each one it does not hold, once more when it is too slow."""
    asked = list(dict.fromkeys(dois))[:MAX_DOIS]
    a_few = asyncio.Semaphore(_AT_ONCE)

    async def one(doi: str) -> tuple[dict[str, Any], str]:
        async with a_few:
            answer = await _retractions.reference_of(doi, transport=transport)
            # an answer that came too late would cost the work its place, or a source its authors
            return answer if answer[1] != _retractions.TOO_LATE else await _retractions.reference_of(doi, transport=transport)

    async def all_of_them() -> dict[str, tuple[dict[str, Any], str]]:
        held, _why = await _retractions.records_of(asked, _FIELDS, transport=transport)
        left = [d for d in asked if d not in held]
        return {**{d: (held[d], "") for d in asked if d in held}, **dict(zip(left, await asyncio.gather(*(one(d) for d in left))))}

    try:
        return await asyncio.wait_for(all_of_them(), LOOKUP_SECONDS)
    except asyncio.TimeoutError:
        return None


def _main_title(title: Any) -> str:
    return re.split(r":\s", str(title or ""), maxsplit=1)[0]


async def _book_record(work: dict[str, Any], transport: httpx.AsyncBaseTransport | None) -> tuple[dict[str, Any], str]:
    """``(Open Library's record of a work that has no identifier, why there is none)``, in the shape :func:`_cited_from` reads:
    the title is the work's (with or without the subtitle), its first author is among the authors, and an edition is of its
    year. Never raises."""
    first, title, year = _fold(next(iter(_families(work["authors"])), "")), _main_title(work["title"]), str(work["year"])
    try:
        async with httpx.AsyncClient(timeout=_retractions._TIMEOUT_S, transport=transport, follow_redirects=True,
                                     headers={"User-Agent": _retractions._USER_AGENT}) as client:
            r = await client.get(OPEN_LIBRARY, params={"title": title, "author": first, "limit": "20",
                                                       "fields": "title,subtitle,author_name,publish_year"})
        if r.status_code != 200:
            return {}, f"it has no DOI, and Open Library answered with an error (status {r.status_code})"
        found = []
        for d in r.json()["docs"]:
            names = [str(a) for a in d.get("author_name") or []]
            forms = {" ".join(_words(d.get("title"))), " ".join(_words(f"{d.get('title')} {d.get('subtitle') or ''}"))}
            if forms & {" ".join(_words(work["title"])), " ".join(_words(title))} and year in map(str, d.get("publish_year") or []) \
                    and first in map(_fold, _families(names)):
                found.append(names)
    except Exception as e:  # noqa: BLE001 -- a lookup never stops a study
        return {}, f"it has no DOI, and Open Library could not be asked ({type(e).__name__})"
    if not found:
        return {}, "it has no DOI, and Open Library holds no work of this title, first author and year"
    given = {_fold(f) for f in _families(work["authors"])}
    names = max(found, key=lambda a: len(given & {_fold(f) for f in _families(a)}))  # one record may name fewer of the authors
    return {"title": work["title"], "author": [{"name": a} for a in names], "issued": year}, ""


async def _book_records(works: list[dict[str, Any]], transport: httpx.AsyncBaseTransport | None) -> dict[int, tuple[dict[str, Any], str]]:
    """:func:`_book_record` of each of the first :data:`MAX_DOIS` works, by its ``id``, one after another within
    :data:`LOOKUP_SECONDS`."""
    out: dict[int, tuple[dict[str, Any], str]] = {}

    async def each() -> None:
        for w in works[:MAX_DOIS]:
            out[id(w)] = await _book_record(w, transport)

    try:
        await asyncio.wait_for(each(), LOOKUP_SECONDS)
    except asyncio.TimeoutError:
        pass
    return out


async def record_entries(
    works: list[dict[str, Any]], sources: list[tuple[str, str]], known: set[str] | None = None, *, offline: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """``(literature entries, what is to be told)``: one entry per work the commission gives by its record alone (``title``,
    ``authors``, ``year`` and, when it has one, ``doi`` or ``arxiv_id``), holding what the record of that identifier says of
    it (Open Library's for a work without one), or, when one of ``sources`` (``(title, full text)``) lists it and speaks of
    it, the entry of a work known through that source. A work whose identifier is registered for another title is left out,
    and so is one of which no record was found (none exists, nobody answered, ``offline``), unless a source speaks of it: it
    is then held without its identifier, which nothing confirms. ``known``: DOIs and titles already in the literature, left
    out. Never raises."""
    have = {_retractions.normalize_doi(k) or " ".join(_words(k)) for k in known or set()}
    wanted = [(w, _identifier(w)) for w in works]
    wanted = [(w, doi) for w, doi in wanted if (not doi or doi not in have) and " ".join(_words(w["title"])) not in have]
    answers = {} if offline else await _answers([doi for _w, doi in wanted if doi], transport)
    books = {} if offline else await _book_records([w for w, doi in wanted if not doi], transport)
    out, why = [], []
    for w, doi in wanted:
        found, failed = (answers or {}).get(doi) or books.get(id(w)) or (
            {}, "offline" if offline else "the lookup was not answered in time")
        record = _cited_from(found)
        if record["title"] and not _same_title(record["title"], w["title"]):
            why.append(f"{w['title']!r} is left out: {doi} is registered for another title, {record['title']!r}")
            continue
        if [_fold(f) for f in _families(record["authors"])] == [_fold(f) for f in _families(w["authors"])]:
            record["authors"] = []  # the same people: as the commission writes them (a record may print "P. SMITH")
        meta = {**w, **{k: record[k] for k in ("authors", "year", "venue") if record[k]}, "source": RECORD}
        told = _said_of(meta, sources)
        if not record["title"]:
            why.append(f"no library record of {w['title']!r} was found ({failed or f'the record of {doi} has no title'}); "
                       + ("it is cited only through the source that speaks of it" if told else "it is left out"))
            meta = {k: v for k, v in meta.items() if k not in ("doi", "arxiv_id")}
        if told:
            out.append(_through(meta, list(dict.fromkeys(name for name, _s in told)), told))
            continue
        if not record["title"]:
            continue
        # No identifier and no volume here: a number of the text counts as one the work states (core/citation_support.py).
        said = f"{', '.join(meta['authors'])}. {w['title']}. " + (f"{meta['venue']}, " if meta.get("venue") else "")
        out.append({"content": f"{w['title']}\n\nFI has not read this work and holds only its record: {said}{meta['year']}.",
                    "metadata": meta})
    return out, why


# --- what a supplied paper is, from what its text prints at its start ---
#: How much of a text is its start, and how near to the title the first author's name must stand in it (characters).
_START, _NEAR = 4000, 400
#: At most this many of the DOIs, and of the arXiv ids, a text prints at its start are asked about.
_MAX_PRINTED = 5
_ARXIV_ID_RE = re.compile(r"(?i)arxiv(?:\.org/(?:abs|pdf)/|[:.]\s*)(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?!\d)")
#: Accents a PDF's text holds as characters of their own ("Mu´noz"), and letters that no normal form makes plain.
_LOOSE_ACCENTS = dict.fromkeys(map(ord, "\u00b4\u00a8\u0060\u02c6\u02dc\u02c7\u02d8\u02d9\u02da\u00b8\u02db\u02dd"))
_PLAIN = {**_LOOSE_ACCENTS, ord("\u0131"): "i", ord("\u0142"): "l", ord("\u0141"): "L", ord("\u00f8"): "o", ord("\u00d8"): "O",
          ord("\u0111"): "d", ord("&"): " and "}
#: What Crossref and doi.org call a text that can be a supplied paper; the record of a dataset or a figure is not it.
_TEXT_TYPES = frozenset((*_retractions.TEXT_TYPES, "article", "article-journal", "paper-conference", "chapter", "thesis", "manuscript"))
#: What a line starts with that speaks of another work: a notice about it, a comment on it or its supplement.
_NOTICE_RE = re.compile(r"(?i)^\W*(?:(?:author|publisher)\W{0,3}s?\s+)?(?:errat|corrigend|correction|addend|comment|reply|response to|"
                        r"discussion|closure|retraction|review (?:of|for)\b|(?:book|paper|article|manuscript|peer) review\b|"
                        r"support(?:ing|ive) |(?:electronic )?supplement)")
#: What a text says at its start when it is no article: the heading of a supplement or of a notice, or a thesis's own words.
_OTHER_KIND_RE = re.compile(
    r"(?im)^[^\w\n]*(?:(?:electronic )?(?:supplement(?:ary|al)?|supporting) (?:information|materials?|methods?|notes?|figures?|tables?|text|"
    r"data|appendi\w+)(?: \(esi\)| s?\d+)?[ :]*$|(?:supplementary|supporting) (?:information|materials?) (?:for|to)\b(?!.*\b(?:is|are|can)\b)|"
    r"(?:erratum|corrigendum|correction|addendum|retraction(?: note)?)[ :]*$)|in the format provided by the")
_THESIS_RE = re.compile(r"(?i)\b(?:thesis|dissertation)\b[^.]{0,80}\b(?:submitted|presented|degree)|"
                        r"\bsubmitted\b[^.]{0,80}\b(?:thesis|dissertation)|in partial fulfil")
#: The words a page prints above its paper's title, besides those of the paper's own record (its journal, publisher and
#: authors), numbers and words of one or two letters; and what makes a whole line one of the page: an identifier, a link or
#: where the paper appeared ("Published as a conference paper at ...").
_PAGE_WORDS = frozenset(
    "the and for from with this that has been not its are all title type article articles letter letters review report reports paper "
    "papers research original full short brief rapid communication communications tutorial perspective editorial invited special issue "
    "topical regular contributed featured focus open access free online first published publication publications publishing accepted "
    "received revised submitted available version preprint draft manuscript author authors press journal proceedings conference proc "
    "vol volume number issue page pages contents lists sciencedirect homepage copyright rights reserved licence license "
    "under work distributed creative commons attribution licensed terms citation cite please repository peer reviewed retracted "
    "january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec".split())
_PAGE_LINE_RE = re.compile(r"(?i)10\.\d{4,9}/|https?:|www\.|\barxiv\b|\u00a9|\biss?n\b|^\W*(?:published|accepted|submitted|to appear)\b")
#: What stands before the title where a page says how to cite its paper: "Citation: A. Author (2011) <the title>".
_TO_CITE_RE = re.compile(r"(?is)\b(?:citation|cite this|to cite)\b(?:(?!10\.\d{4}|\b(?:1[6-9]|20)\d\d\b).)*(?:1[6-9]|20)\d\d\W*$")
#: A title that goes on after the record's: a part's number, a lone letter, "II: ..." or "Part 2" (a number stuck to the
#: title's last word is a footnote's mark).
_PART_RE = re.compile(r"(?=[\s.,:;(\u2013\u2014-])(?:[^\w\n]*(?:\d{1,2}|[IVX]{2,4})\b|\W*(?:\d{1,2}|[A-Z]|[IVX]{2,4})[.:)]?[^\w\n]*(?:\n|$)|"
                      r"\W*[IVX]{2,4}[.:]\s|\W*(?i:part)\W+(?:\d|[IVX]+\b|[A-Z]\b|(?i:one|two|three|four)\b))")
#: Where a title may begin: a line, a wide gap of a page's layout, or straight after the identifier; "#" or "Title:" before
#: it, but no quotation mark (a title quoted is another work's).
_BEGINS_RE = re.compile(r"(?i)(?:^|\n|\t|\s{3}|10\.\d{4,9}/\S+\s)[^\w\n\"'\u201c\u2018\u00ab]*(?:title\s*:[^\w\n]*)?$")
_ENDS_RE = re.compile(r"[^\w\n]*\w?[^\w\n]*(?:\n|\s{3}|$)")
#: A text that reads as a paper has two of these: the headings of an abstract, an introduction and a list of references, works
#: cited, and the day it was received or published. Of another text no title is sent to a library.
_PAPER_RES = tuple(re.compile(rf"(?im)^[^\w\n]*(?:[\dIVX]{{1,5}}[^\w\n]+)?(?:{h})\b(?:[^\w\n]*$|[ \t]*[:.\u2014\u2013-]|[ \t]+(?-i:[A-Z]))") for h in (
    r"abstract|a b s t r a c t|summary", "introduction", "references|bibliography|literature cited|works cited")) + (
    re.compile(r"\bet al\b|\[\d{1,3}(?:[,\u2013-] ?\d{1,3})*\]"),
    re.compile(r"(?im)^[^\w\n]*(?:received|accepted|published)\b(?: online)?\W{0,4}(?:\d{1,2}\W{1,3}[a-z]+|[a-z]+\W{1,3}\d{1,2})\W{1,3}(?:1[6-9]|20)\d\d\b"))
#: Lines before a title that are not one, and the line that ends it.
_NO_TITLE_RE = re.compile(r"(?i)https?:|www\.|@|\bdoi\b|10\.\d{4}|\u00a9|\bissn\b|\bvol(?:ume)?\b|\((?:1[6-9]|20)\d\d\)|journal|"
                          r"conference|\barxiv\b|accepted|received|published|citation|permission|\brights\b|\breport no|"
                          # a path, a file's name or a machine's own line: it says who and where the person is
                          r"\\|\bfile:|(?<!\S)[~.]*(?:/[\w.~-]+){2}|\.(?:pdf|docx?|txt|md|tex|html?|rtf|odt)\b|"
                          r"^\W*(?:printed|saved|created|edited|sent|shared|exported|scanned|downloaded) (?:by|from|on|to|for)\b")
_TITLE_OVER_RE = re.compile(r"(?i:^\W*(?:abstract|summary|introduction|by|authors?)\b|@|universit|institut|department|laborator)|"
                            r"\b[A-Z]\.[ -]?(?:[A-Z]\.|[A-Z][a-z])|[a-z][\d\u2217*\u2020\u2021\u00a7]")


def _plain(text: Any) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(text or "").translate(_PLAIN)) if not unicodedata.combining(c))


def _letters(text: str) -> tuple[str, list[int]]:
    """``text`` as its letters and digits alone, in lower case and without accents, and where in ``text`` each one stands:
    line breaks, dashes, ligatures and footnote marks make no difference to what it says."""
    out = [(d, i) for i, c in enumerate(text) for d in _plain(c).casefold() if d.isalnum()]
    return "".join(d for d, _i in out), [i for _d, i in out]


def _whole_title(record: dict[str, Any]) -> str:
    """A record's title with its subtitle, no mark-up, and no "RETRACTED:" a publisher put before it."""
    def text(v: Any) -> str:
        v = html.unescape(str((v[0] if v else "") if isinstance(v, list) else v or ""))
        return " ".join(html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", "", v)).split())

    title = re.sub(r"(?i)^\W*(?:retracted|withdrawn)(?: article)?\W+", "", text(record.get("title")))
    sub = text(record.get("subtitle"))
    return title if _letters(sub)[0] in _letters(title)[0] else f"{title}: {sub}"


def _named(words: list[str], family: list[str], i: int) -> bool:
    """Whether the author's ``family`` name stands at ``words[i]``, with up to three affiliation letters stuck to its end."""
    *first, want = [f.casefold() for f in family]
    got = [w.casefold() for w in words[i:i + len(family)]]
    return (len(got) == len(family) and got[:-1] == first and (words[i][0].isupper() or family[0][0].islower())
            and (got[-1] == want or len(want) > 3 and got[-1].startswith(want) and len(got[-1]) - len(want) <= 3))


def _opens_with(before: str, record: dict[str, Any]) -> bool:
    """Whether the title that follows ``before`` is the text's own: above it stands nothing but what a page prints above its
    paper (:data:`_PAGE_WORDS`, a front matter of "key: value" lines). Any other line says that the text is something else,
    which lists or discusses the work, or corrects or completes it."""
    before = re.sub(r"(?is)^\s*---\n(?:.*?\n---\n|.*\ntitle\s*:\W*$)", "", before)
    own = {w.casefold() for v in (_whole_title(record), *(record.get(k) for k in ("container-title", "short-container-title", "publisher", "author")))
           for w in re.findall(r"[^\W\d_]+", _plain(v)) if len(w) > 1}
    return all(not _NOTICE_RE.match(line) and (_PAGE_LINE_RE.search(line) or all(
        len(w) < 3 or w in _PAGE_WORDS or any(o.startswith(w) or o == w[:-1] for o in own)
        for token in _plain(line).casefold().split() if not re.search(r"\d", token) for w in re.findall(r"[^\W_]+", token)))
        for line in before.splitlines())


def shown_in(text: str, record: dict[str, Any], *, printed: bool) -> str:
    """The title of ``record`` (Crossref's or doi.org's) when it is the very work ``text`` is, else "": the text opens with
    that whole title (:func:`_opens_with`) and its first author's family name stands by it, and the text does not say that it
    is a supplement, a notice or a thesis. arXiv's stamp, or the page's own words on how to cite it, say as much as an opening.
    A title found by asking for one (not ``printed``: the text does not give the record's identifier) must have at least four
    words and be followed by that author and nothing else."""
    given = record.get("author")
    author = next((a for a in given if isinstance(a, dict)), {}) if isinstance(given, list) else {}
    whole = str(author.get("family") or author.get("literal") or author.get("name") or "")
    family = re.findall(r"[^\W\d_]+", _plain(whole if author.get("family") else (whole.split() or [""])[-1]))
    if not family:
        return ""
    initials = {w[0].casefold() for w in re.findall(r"[^\W\d_]+", _plain(author.get("given") or whole))}
    start, (held, at), title = text[:_START], _letters(text[:_START]), _whole_title(record)
    want, notice = _letters(title)[0], bool(_NOTICE_RE.match(title))
    if not want or len(_words(title)) < (3 if notice else 0 if printed else _retractions._MIN_TITLE_WORDS):
        return ""
    stamp = re.match(r"(?i)10\.48550/(arxiv)\.(.+)", str(record.get("DOI") or ""))
    itself = bool(stamp and re.search(rf"(?i)arxiv:{re.escape(stamp[2])}(?:v\d+)?\s*\[", start))
    if not itself and (_OTHER_KIND_RE.search(start) and not notice
                       or _THESIS_RE.search(start) and record.get("type") not in ("dissertation", "thesis")):
        return ""
    around = [(start[:at[m.start()]], start[at[m.end() - 1] + 1:]) for m in re.finditer(re.escape(want), held)]
    itself = itself or any(_TO_CITE_RE.search(before) for before, _after in around)
    for before, after in around:
        if _PART_RE.match(after) or not _BEGINS_RE.search(before) or not (itself or _opens_with(before, record)):
            continue
        words = re.findall(r"[^\W\d_]+", _plain(after[:_NEAR]))
        for i, w in enumerate(words):
            if _named(words, family, i):
                return title
            if not (len(w) == 1 or w.casefold() in ("by", "author", "authors") or w[0].isupper() and w[0].casefold() in initials):
                break
        if printed and _ENDS_RE.match(after):
            words += re.findall(r"[^\W\d_]+", _plain(before[-_NEAR:]))
            if any(_named(words, family, i) for i in range(len(words))):
                return title
    return ""


def _printed_identifiers(text: str) -> list[str]:
    """The DOIs a text prints at its start, and the DOI arXiv registers for each arXiv id it prints there."""
    dois = [_retractions.normalize_doi(d.rstrip(".)]")) for d in _DOI_RE.findall(text[:_START])]
    arxiv = [_identifier({"arxiv_id": a.lower()}) for a in _ARXIV_ID_RE.findall(text[:_START])]
    return [*[d for d in dict.fromkeys(dois) if d][:_MAX_PRINTED], *[d for d in dict.fromkeys(arxiv) if d][:_MAX_PRINTED]]


def _title_to_ask(text: str) -> str:
    """The first lines of a text that can be its title, to look the work up by; "" when the text does not read as a paper.
    A wrong guess costs a lookup: what comes back is taken only when :func:`shown_in` the text."""
    if sum(bool(r.search(text)) for r in _PAPER_RES) < 2:
        return ""
    if given := re.search(r"(?im)^title[ \t]*:[ \t]*(\S.*)", text[:_START]):
        return "" if _NO_TITLE_RE.search(given.group(1)) else given.group(1).strip("\"' \r")[:300]
    lines: list[str] = []
    for raw in re.split(r"\n|\t|\s{3,}", text[:_START]):
        line = " ".join(raw.strip(" #*").split())
        wordy = len(re.findall(r"[^\W\d_]{2,}", line)) > 1
        if not lines and (not wordy or line[0].islower() or _NO_TITLE_RE.search(line) or _retractions._HEADER_RE.search(line)):
            continue
        if lines and (_TITLE_OVER_RE.search(line) or _NO_TITLE_RE.search(line) or len(lines) == 3 or not line and len(" ".join(lines)) > 30):
            break
        lines += [line] if line else []
    return " ".join(lines)[:300]


def _the_one(text: str, found: list[tuple[str, dict[str, Any]]], *, printed: bool) -> tuple[str, dict[str, Any], str]:
    """``(identifier, record, "")`` of the one record that is this paper, or why none is taken. Of a preprint and the
    published work, both this paper, the published one is taken."""
    shown = [(d, r, shown_in(text, r, printed=printed)) for d, r in found if (r.get("type") or "article") in _TEXT_TYPES]
    here = [(d, r) for d, r, title in shown if title]
    if len({_letters(title)[0] for _d, _r, title in shown if title}) > 1:
        return "", {}, "its start names several works"
    last = [(d, r) for d, r in here if r.get("type") != "posted-content" and not d.startswith(_retractions._ARXIV_PREFIX)] or here
    if len(last) > 1:
        return "", {}, f"several library records fit it ({', '.join(d for d, _r in last)})"
    return (*last[0], "") if last else ("", {}, "")


async def _what_they_are(
    texts: dict[int, str], answers: dict[str, tuple[dict[str, Any], str]], transport: httpx.AsyncBaseTransport | None,
) -> dict[int, tuple[str, dict[str, Any], str]]:
    """``{index: (identifier, record, why there is none)}`` for the supplied papers that came with no identifier: by the
    one its text prints (``answers``: its record), else by its title, one Crossref request at a time."""
    out: dict[int, tuple[str, dict[str, Any], str]] = {}
    ask: dict[int, str] = {}
    for i, text in texts.items():
        ids = _printed_identifiers(text)
        records = [(d, answers[d][0]) for d in ids if answers.get(d, ({},))[0]]
        out[i] = _the_one(text, records, printed=True)
        if out[i][1] or out[i][2]:
            continue
        query = _title_to_ask(text)
        other = [d for d, _r in records]
        if query and len(ask) < _retractions._MAX_TITLE_LOOKUPS:
            ask[i] = query
        out[i] = ("", {}, "; ".join(x for x in (
            f"{', '.join(other)}, printed at its start, is not shown to be this paper" if other else
            "; ".join(dict.fromkeys(answers[d][1] for d in ids if d in answers)),
            "no library record found by its title is shown to be this paper" if i in ask else
            "too many papers to look up by title in one pass" if query else "it does not read as a paper") if x))

    async def by_title() -> None:
        async with httpx.AsyncClient(timeout=_retractions._TIMEOUT_S, transport=transport, follow_redirects=True,
                                     headers={"User-Agent": _retractions._USER_AGENT}) as client:
            for n, (i, query) in enumerate(ask.items()):
                if n:
                    await _retractions._sleep(_retractions._GAP_S)
                items, why, unreachable = await _retractions.search_title(client, query, _FIELDS)
                found = [(d, r) for r in items if (d := _retractions.normalize_doi(r.get("DOI")))]
                doi, record, several = _the_one(texts[i], found, printed=False)
                out[i] = (doi, record, several or why or ("" if record else out[i][2]))
                if unreachable:
                    for j in list(ask)[n + 1:]:
                        out[j] = ("", {}, why)
                    return

    try:
        await asyncio.wait_for(by_title(), LOOKUP_SECONDS)
    except Exception as e:  # noqa: BLE001 -- a lookup never stops a study
        why = (f"the lookup by title took longer than {LOOKUP_SECONDS} s" if isinstance(e, asyncio.TimeoutError)
               else f"Crossref could not be reached: {_retractions._network_failure(e)}")
        out.update({i: ("", {}, why) for i in ask if not out[i][1]})
    return out


async def fill_in(
    entries: list[Any], *, transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[Any], list[str]]:
    """``(entries, why some stay as they were)``, for the sources a person supplied. One with a DOI or an arXiv id but no
    authors, year or journal gets the missing ones from the record of that identifier, when it has the source's title. One
    with no identifier is first identified from what its text prints at its start (:func:`_what_they_are`) and then gets the
    record's identifier, and its title where only the file's name stood for one. What the source already says is never
    replaced, no two entries become one work, and nothing is taken from a record not shown to be this paper. Never raises."""
    supplied = {i: e.get("metadata") or {} for i, e in enumerate(entries) if isinstance(e, dict)
                and (e.get("metadata") or {}).get("source") in ("user_supplied", "local_paper")}
    wanted = {i: doi for i, meta in supplied.items() if (doi := _identifier(meta))
              and not (meta.get("authors") and meta.get("year") and (meta.get("venue") or not meta.get("doi")))}
    texts = {i: str(entries[i].get("content") or "") for i, meta in supplied.items()
             if not _identifier(meta) and not meta.get("doi") and (meta.get("title_from_file") or not meta.get("authors"))}
    private = [i for i, text in texts.items() if _retractions.says_private(text, supplied[i].get("title"))]
    why = [f"{supplied[i].get('title') or ''}: {_retractions.PRIVATE}" for i in private]
    texts = {i: text for i, text in texts.items() if i not in private}
    if not wanted and not texts:
        return entries, why
    answers = await _answers([*wanted.values(), *(d for t in texts.values() for d in _printed_identifiers(t))], transport)
    if answers is None:
        return entries, [*why, f"the lookup took longer than {LOOKUP_SECONDS} s"]
    out = list(entries)

    def another_is(i: int, *keys: str) -> bool:
        """Whether another source, as it stands now, has this identifier or title: one work is one entry of the References,
        so a second one of it would vanish and move the numbers after it."""
        return any(k and k in (_identifier(m), "" if m.get("title_from_file") else " ".join(_words(m.get("title"))))
                   for j, e in enumerate(out) if j != i and isinstance(e, dict) for m in [e.get("metadata") or {}] for k in keys)

    for i, doi in wanted.items():
        found, failed = answers.get(doi, ({}, f"{doi} is beyond the first {MAX_DOIS} identifiers and was not asked"))
        meta = supplied[i]
        record = _cited_from(found)
        named = shown_in(str(entries[i].get("content") or ""), found, printed=True) if meta.get("title_from_file") else ""
        if not found or not record["title"]:
            why.append(failed or f"the record of {doi} has no title")
        elif not named and not _same_title(record["title"], meta.get("title")):
            why.append(f"{meta['title']}: {doi}, the identifier it came with, is not shown to be this paper ({record['title']!r})"
                       if meta.get("title_from_file") else f"{doi} is registered for another title: {record['title']}")
        elif named and another_is(i, " ".join(_words(named))):
            why.append(f"{meta.get('title')}: it is {named!r}, which another source of the study already is")
        else:
            out[i] = {**out[i], "metadata": {
                **{k: v for k, v in meta.items() if not named or k != "title_from_file"}, **({"title": named} if named else {}),
                **{k: record[k] for k in ("authors", "year", "venue") if record[k] and not meta.get(k)}}}
    for i, (doi, found, failed) in (await _what_they_are(texts, answers, transport)).items() if texts else ():
        meta, record = supplied[i], _cited_from(found)
        record["title"] = shown_in(texts[i], found, printed=True)
        name = str(meta.get("title") or "")
        if found and not meta.get("title_from_file") and not _same_title(record["title"], name):
            failed = f"its start is that of another title, {record['title']!r}"
        elif found and another_is(i, doi, " ".join(_words(record["title"]))):
            failed = f"it is {record['title']!r}, which another source of the study already is"
        if failed or not found:
            why.append(f"{name}: {failed}")
            continue
        arxiv = doi.removeprefix(_retractions._ARXIV_PREFIX + "arxiv.")
        out[i] = {**out[i], "metadata": {
            **{k: v for k, v in meta.items() if k != "title_from_file"},
            **({"title": record["title"]} if meta.get("title_from_file") or not name else {}),
            **{k: record[k] for k in ("authors", "year", "venue") if record[k] and not meta.get(k)},
            **({"arxiv_id": arxiv} if arxiv != doi else {"doi": doi})}}
    return out, list(dict.fromkeys(why))


def _through(work: dict[str, Any], listed: list[str], said: list[tuple[str, str]]) -> dict[str, Any]:
    """The entry of a work FI knows through the sources that list it: ``said``, the sentences ``(source, sentence)``."""
    content = (f"{work['title']}\n\nFI has not read this work. It is listed in the references of "
               + " and ".join(f'"{t}"' for t in listed) + ". What may be said of it is what that source says; cite "
               "both. The sentences that cite it there:\n" + "\n".join(f'- {s} ("{t}")' for t, s in said))
    return {"content": content, "metadata": {**{k: work.get(k) or "" for k in ("title", "authors", "year", "venue", "doi")},
                                             **({"arxiv_id": work["arxiv_id"]} if work.get("arxiv_id") else {}),
                                             "source": SOURCE, "listed_in": listed, "content_quality": "snippet"}}


def _families(authors: list[str]) -> list[str]:
    return [str(a).split()[-1] for a in authors if str(a).split()]


def _said_of(work: dict[str, Any], sources: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """``(source, sentence)`` for each sentence about ``work`` in the ``sources`` whose reference list holds its title. A
    sentence that gives the year a letter ("2011a") is left out: that source lists several works of the year."""
    title = f" {' '.join(_words(work['title']))} "
    return [(name, s) for name, text in sources
            if title in f" {' '.join(_words(_split_references(text)[1]))} "
            for s in sentences_about(text, _families(work["authors"]), str(work["year"]))
            if not re.search(rf"\b{work['year']}[a-z]\b", s)]


async def entries_for(
    commission_text: str, sources: list[tuple[str, str]], known: set[str] | None = None,
    *, transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """``(literature entries, why nothing could be looked up)``: one entry per work ``commission_text`` names and the
    reference list of one of ``sources`` (``(title, full text)``) gives a DOI for. ``known``: DOIs and titles (any case)
    already in the literature, left out. Never raises."""
    try:
        have = {_retractions.normalize_doi(k) or " ".join(_words(k)) for k in known or set()}
        dois = [d for d in dict.fromkeys(d for _t, text in sources for d in listed_dois(text)) if d not in have]
        skipped = f"{len(dois) - MAX_DOIS} DOI(s) beyond the first {MAX_DOIS} were not asked" if len(dois) > MAX_DOIS else ""
        dois = dois[:MAX_DOIS]
        try:
            items, why = await asyncio.wait_for(_retractions.records_of(dois, _FIELDS, transport=transport), LOOKUP_SECONDS)
        except asyncio.TimeoutError:
            return [], f"the lookup took longer than {LOOKUP_SECONDS} s"
        why = "; ".join(x for x in (why, skipped) if x)
        records = [w for w in (_record(items[d]) for d in dois if d in items) if w]
        named = [(w, name_stretches(commission_text, w["families"], w["year"])) for w in records
                 if " ".join(_words(w["title"])) not in have]
        named = [(w, st) for w, st in named if st]
        out = []
        for w, stretches in named:
            if any(v["doi"] != w["doi"] and any(a < d and c < b for a, b in stretches for c, d in other)
                   for v, other in named):
                continue  # the same words name several works: which one is meant is not known
            listing = [(t, text) for t, text in sources if w["doi"] in listed_dois(text)]
            listed = [t for t, _text in listing]
            others = [v for v in records if v["doi"] != w["doi"]]
            # only a source that lists this DOI: another one's "Name et al. (year)" may be another work
            said = [(t, s) for t, text in listing for s in sentences_about(text, w["families"], w["year"], others)]
            if not said:
                continue  # no sentence of a source can be shown for it: FI would have nothing to cite it through
            out.append(_through(w, listed, said))
        return out, why
    except Exception as e:  # noqa: BLE001 -- a lookup never stops a study
        return [], f"the lookup failed ({type(e).__name__})"
