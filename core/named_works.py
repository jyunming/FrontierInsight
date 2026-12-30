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

:func:`fill_in` asks the same way for the sources a person supplied with an identifier but no authors, year or journal, and
:func:`record_entries` for the works a commission gives by their library record alone (no text): the paper may say who
introduced or studied what such a work's title names, and when, and what a supplied source that lists the work says of it.
"""
from __future__ import annotations

import asyncio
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
_FIELDS = "DOI,title,author,issued,container-title"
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
        return " ".join(v.split()) if isinstance(v, str) else ""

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


async def fill_in(
    entries: list[Any], *, transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[Any], list[str]]:
    """``(entries, why some stay as they were)``: each source a person supplied that has a DOI or an arXiv id but no
    authors, year or journal gets the missing ones from the record of that identifier (:func:`retractions.reference_of`),
    so the References print more than a title. What the source already says is never replaced, and a record with another
    title is another work's: nothing is taken from it. Never raises."""
    wanted = {i: doi for i, e in enumerate(entries) if isinstance(e, dict)
              for meta in [e.get("metadata") or {}]
              if meta.get("source") in ("user_supplied", "local_paper") and (doi := _identifier(meta))
              and not (meta.get("authors") and meta.get("year") and (meta.get("venue") or not meta.get("doi")))}
    if not wanted:
        return entries, []
    answers = await _answers(list(wanted.values()), transport)
    if answers is None:
        return entries, [f"the lookup took longer than {LOOKUP_SECONDS} s"]
    out, why = list(entries), []
    for i, doi in wanted.items():
        found, failed = answers.get(doi, ({}, f"{doi} is beyond the first {MAX_DOIS} identifiers and was not asked"))
        meta = out[i].get("metadata") or {}
        record = _cited_from(found)
        if not found or not record["title"]:
            why.append(failed or f"the record of {doi} has no title")
        elif not _same_title(record["title"], meta.get("title")):
            why.append(f"{doi} is registered for another title: {record['title']}")
        else:
            out[i] = {**out[i], "metadata": {**meta, **{k: record[k] for k in ("authors", "year", "venue")
                                                       if record[k] and not meta.get(k)}}}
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
