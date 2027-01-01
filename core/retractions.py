"""Whether a retrieved source has been retracted, looked up in Crossref.

Crossref holds the Retraction Watch database and publishers' own notices as ``updated-by`` entries on the retracted
work (``{"type": "retraction", "DOI": <the notice>, "source": "retraction-watch", "updated": {...}}``). After the
literature search de-duplicates what it found, every DOI not yet looked up is asked about in one request per
:data:`BATCH_SIZE` DOIs (``/works?filter=doi:A,doi:B&select=DOI,updated-by``), one request at a time: Crossref's public
pool allows one request at a time and five a second. That holds within one quest; several quests of a ``--fleet``
each ask on their own (there is no lock across quests), so a busy moment can answer "too many requests", which is
retried once and otherwise leaves the sources "not checked". No email goes with the request (FI sends none to a search
service). When Crossref cannot be reached, the batches after the first are not tried: every one would wait out the
same timeout.

Each source's ``metadata["retraction"]`` becomes one of:

- ``retracted``: its latest withdrawing notice (a type in :data:`RETRACTED_TYPES`) is not followed by a
  reinstatement; ``metadata["retraction_note"]`` says which notice and when.
- ``not_retracted``: Crossref answered, holds the DOI, and lists no such notice (or a later reinstatement).
- ``not_checked``: no answer (a network error, a timeout, an error status, an answer that could not be read), Crossref
  does not hold the DOI (an arXiv DOI is not sent at all: Crossref holds no arXiv record), or the DOI could not be
  read. Never read as "not retracted"; the next literature pass asks again.
- ``no_doi``: nothing to look up.

A retracted source is marked ``[retracted]`` in every prior-work block (``core.engine._format_lit_header``) and in the
claim check's source list, and :func:`apply_to_claims` makes every claim that rests on or cites one ``unsupported``.
A paper the person pinned (``knowledge.local_papers``) or dropped into ``inputs/papers/`` usually has no DOI: its DOI
is looked up by title in Crossref (:func:`find_doi_by_title`) and accepted only when a record's title is the same
title (equal once case, accents and punctuation are ignored) and the first author and the year (within one) agree wherever the
paper states them. A title that matches no record, or several different DOIs, or a lookup that fails, leaves it ``not_checked``: never a
guess. The DOI found is kept as ``metadata["retraction_doi"]``; the paper's own ``doi`` field is left alone.

The rows go to ``.fi/literature_queries.json`` (stage ``retractions``), the sealed record of the search, and
:func:`summary_line` is the one line ``run.log`` gets. Nothing here raises: a lookup that fails leaves the sources
``not_checked`` and the quest goes on.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, unquote

import httpx

CROSSREF_WORKS = "https://api.crossref.org/works"
RETRACTED = "retracted"
NOT_RETRACTED = "not_retracted"
NOT_CHECKED = "not_checked"
NO_DOI = "no_doi"
#: Crossref update types that withdraw the work itself. A correction, an expression of concern or a partial retraction
#: is kept in the record's notices but does not mark the source.
RETRACTED_TYPES = frozenset({"retraction", "withdrawal", "removal"})
#: A notice that puts a withdrawn work back: a retraction followed by one is not in force.
_REINSTATED = "reinstatement"
#: DOIs per request: well inside a URL's length, and one request for a usual quest's sources.
BATCH_SIZE = 40
_TIMEOUT_S = 15.0
#: Between two requests, so the public pool's five a second is never reached.
_GAP_S = 0.25
#: One more try after a "too many requests" answer, after at most this long.
_RETRY_WAIT_S = 2.0
_MAX_RETRY_WAIT_S = 10.0
_USER_AGENT = "FrontierInsight/1.0"
#: Why :func:`reference_of` has no record when doi.org was too slow (another ask may bring it).
TOO_LATE = "doi.org did not answer in time"
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_ARXIV_PREFIX = "10.48550/"
ARXIV_WHY = "an arXiv preprint: Crossref holds no arXiv record"
#: What the notices' ``source`` field says, in words a reader knows.
_SOURCE_NAMES = {"retraction-watch": "Retraction Watch", "publisher": "the publisher"}
_UNREADABLE_DOI = "the DOI could not be read"
#: Sources the person supplied: no DOI in their metadata, so the DOI is looked up by title.
_OWN_SOURCES = frozenset({"local_paper", "user_supplied"})
#: A first line of a PDF's text that is a page header, not a title.
_HEADER_RE = re.compile(r"(?i)contents lists available|published as a|available online|journal homepage|arxiv|preprint|"
                        r"^page \d|downloaded from|all rights reserved|copyright")
_MIN_TITLE_WORDS = 4
#: What a document that is not to be passed on says of itself. Of such a text nothing is sent to a library, not even its
#: title; a published paper that happens to use the words only keeps the name it was given.
_PRIVATE_RE = re.compile(r"(?i)\bconfidential\b(?! (?:patient )?data\b)|\bproprietary (?:and|information|document)\b|\bcompany (?:private|secret)\b|\btrade secrets?\b|"
                         r"\binternal (?:use|memo|document|only)\b|\bnot for (?:\w+ )?(?:distribution|circulation|release)\b|"
                         r"\bdo not (?:distribute|circulate|forward|share|disclose)\b|機密|机密|內部(?:使用|文件)|禁止外傳|不得外傳")
PRIVATE = "it says that it is confidential or for internal use, so nothing of it was sent to look it up"
#: What Crossref calls a work a title is looked up for: its records of datasets, figures and readers' recommendations of a
#: paper carry the paper's title too, and would fill the few places of an answer.
TEXT_TYPES = ("journal-article", "proceedings-article", "posted-content", "book", "book-chapter", "edited-book", "monograph",
              "report", "dissertation")
#: Title lookups per literature pass, so a folder of hundreds of papers cannot hold a quest up.
_MAX_TITLE_LOOKUPS = 40
NO_TITLE_MATCH = "no DOI found for this paper by its title"
#: A citation in brackets ([1], [2, 3], [W1]): taken out when two texts are compared.
_CITATION_RE = re.compile(r"\[[^\]]*\]")


async def _sleep(seconds: float) -> None:
    """The wait between requests (tests replace it)."""
    await asyncio.sleep(seconds)


def normalize_doi(value: Any) -> str:
    """A DOI in Crossref's form (lower case, no resolver prefix, not URL-encoded), or "" when ``value`` is not a DOI.
    A DOI with a comma is not one either: the comma separates the filter's DOIs."""
    doi = unquote(str(value or "").strip())
    doi = re.sub(r"(?i)^(?:(?:https?://)?(?:www\.|dx\.)?doi\.org/|doi:\s*)", "", doi).strip().lower()
    return doi if _DOI_RE.match(doi) and "," not in doi else ""


def _notice(update: dict[str, Any]) -> dict[str, str]:
    updated = update.get("updated") or {}
    if not isinstance(updated, dict):
        updated = {}
    date = str(updated.get("date-time") or "")[:10]
    if not date:
        parts = (updated.get("date-parts") or [[]])[0] or []
        date = "-".join(f"{int(p):02d}" if i else str(int(p)) for i, p in enumerate(parts) if str(p).isdigit())
    return {"type": str(update.get("type") or "").lower(), "label": str(update.get("label") or ""),
            "doi": str(update.get("DOI") or ""), "date": date, "source": str(update.get("source") or "")}


def _not_checked(why: str) -> dict[str, Any]:
    return {"status": NOT_CHECKED, "why": why, "notices": []}


def _verdict(item: dict[str, Any]) -> dict[str, Any]:
    updates = item.get("updated-by")
    if updates is not None and not isinstance(updates, list):
        # An answer in a shape this does not know is no answer: never "not retracted".
        return _not_checked("Crossref's answer could not be read")
    notices = [_notice(u) for u in (updates or []) if isinstance(u, dict)]
    if len(notices) != len(updates or []):
        return _not_checked("Crossref's answer could not be read")
    # By date, oldest first. On the safe side: a withdrawing notice with no date counts as the latest, a
    # reinstatement with no date as the earliest, and on one day the withdrawal counts as the later.
    relevant = sorted((n for n in notices if n["type"] in RETRACTED_TYPES or n["type"] == _REINSTATED),
                      key=lambda n: (n["date"] or ("9999" if n["type"] in RETRACTED_TYPES else ""),
                                     n["type"] in RETRACTED_TYPES))
    if not relevant or relevant[-1]["type"] == _REINSTATED:
        why = "Crossref lists no retraction" if not relevant else (
            f"retracted, then reinstated on {relevant[-1]['date'] or 'a later date'}")
        return {"status": NOT_RETRACTED, "why": why, "notices": notices}
    n = relevant[-1]
    why = (n["label"] or n["type"]) + (f" on {n['date']}" if n["date"] else "")
    why += (f", notice {n['doi']}" if n["doi"] else "")
    why += (f", reported by {_SOURCE_NAMES.get(n['source'], n['source'])}" if n["source"] else "")
    return {"status": RETRACTED, "why": why, "notices": notices}


def _network_failure(e: BaseException) -> str:
    """A failed request in words: a certificate problem, a proxy, or no connection; another failure by its name."""
    text = str(e).lower()
    if "certificate" in text or "ssl" in text:
        return "a certificate problem"
    if isinstance(e, httpx.ProxyError) or "proxy" in text:
        return "the proxy refused the request"
    if isinstance(e, httpx.ConnectError):
        return "no connection"
    return f"a network error ({type(e).__name__})"


async def _works(client: httpx.AsyncClient, params: dict[str, str]) -> tuple[list[dict[str, Any]] | None, str, bool]:
    """The records Crossref answers a request with; or ``None``, why there is no answer, and whether Crossref could not be
    reached at all (no more is then asked). One more try when it asks for fewer requests."""
    r: httpx.Response | None = None
    for attempt in (1, 2):
        try:
            r = await client.get(CROSSREF_WORKS, params=params)
        except httpx.TimeoutException:
            return None, "Crossref did not answer in time", True
        except Exception as e:  # noqa: BLE001 -- a lookup never stops a quest
            # The kind of failure (no connection, a proxy, a certificate) is what tells a network apart.
            return None, f"Crossref could not be reached: {_network_failure(e)}", True
        if r.status_code == 429 and attempt == 1:
            try:
                wait = float(r.headers.get("retry-after") or _RETRY_WAIT_S)
            except ValueError:
                wait = _RETRY_WAIT_S
            if wait <= _MAX_RETRY_WAIT_S:
                await _sleep(max(wait, 0.5))
                continue
        break
    assert r is not None  # every try either answers or returns
    if r.status_code != 200:
        return None, ("Crossref asked for fewer requests" if r.status_code == 429
                      else f"Crossref answered with an error (status {r.status_code})"), False
    try:
        items = r.json()["message"]["items"]
        if not isinstance(items, list):
            raise TypeError("no list of items")
    except Exception:  # noqa: BLE001
        return None, "Crossref's answer could not be read", False
    return [i for i in items if isinstance(i, dict)], "", False


async def _ask(client: httpx.AsyncClient, batch: list[str],
               fields: str = "DOI,updated-by") -> tuple[dict[str, dict[str, Any]] | None, str, bool]:
    """Crossref's records for ``batch`` by DOI; or ``None`` and the rest of what :func:`_works` says."""
    items, why, unreachable = await _works(client, {"filter": ",".join(f"doi:{d}" for d in batch),
                                                    "rows": str(len(batch) * 2), "select": fields})
    return None if items is None else {normalize_doi(i.get("DOI")): i for i in items}, why, unreachable


async def records_of(
    dois: list[str], fields: str, *, transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """``({doi: Crossref's record with ``fields``}, why some could not be asked)`` for the normalized ``dois``; an arXiv DOI
    is not sent. Never raises."""
    ask = [d for d in dict.fromkeys(dois) if d and not d.startswith(_ARXIV_PREFIX)]
    out: dict[str, dict[str, Any]] = {}
    failed = ""
    if not ask:
        return out, failed
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_S, transport=transport, follow_redirects=True,
                                     headers={"User-Agent": _USER_AGENT}) as client:
            for start in range(0, len(ask), BATCH_SIZE):
                if start:
                    await _sleep(_GAP_S)
                found, why, unreachable = await _ask(client, ask[start:start + BATCH_SIZE], fields)
                out.update(found or {})
                failed = failed or why
                if unreachable:
                    break
    except Exception as e:  # noqa: BLE001 -- a lookup never stops a quest
        failed = failed or f"the lookup failed ({type(e).__name__})"
    return out, failed


async def reference_of(
    doi: str, *, transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[dict[str, Any], str]:
    """``(the reference doi.org gives for ``doi``, why there is none)``, as a CSL record (title, author, issued,
    container-title). doi.org passes the question to the agency the identifier is registered with, so an arXiv one is
    answered too, which Crossref does not hold. Never raises."""
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_S, transport=transport, follow_redirects=True, headers={
                "User-Agent": _USER_AGENT, "Accept": "application/vnd.citationstyles.csl+json"}) as client:
            r = await client.get("https://doi.org/" + quote(doi, safe="/"))
        if r.status_code != 200:
            return {}, (f"doi.org has no record of {doi}" if r.status_code == 404
                        else f"doi.org answered with an error (status {r.status_code})")
        record = r.json()
        return (record, "") if isinstance(record, dict) else ({}, "doi.org's answer could not be read")
    except httpx.TimeoutException:
        return {}, TOO_LATE
    except ValueError:
        return {}, "doi.org's answer could not be read"
    except Exception as e:  # noqa: BLE001 -- a lookup never stops a quest
        return {}, f"doi.org could not be reached: {_network_failure(e)}"


async def check_dois(
    dois: list[str], *, transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, dict[str, Any]]:
    """``{doi: {"status", "why", "notices"}}`` for every DOI in ``dois`` (normalized, see :func:`normalize_doi`; a value
    that is not a DOI is left out). Never raises: whatever was not answered is ``not_checked``."""
    wanted = list(dict.fromkeys(d for d in (normalize_doi(x) for x in dois) if d))
    out: dict[str, dict[str, Any]] = {}
    ask = []
    for doi in wanted:
        if doi.startswith(_ARXIV_PREFIX):
            out[doi] = _not_checked(ARXIV_WHY)
        else:
            ask.append(doi)
    if not ask:
        return out
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_S, transport=transport, follow_redirects=True,
                                     headers={"User-Agent": _USER_AGENT}) as client:
            for start in range(0, len(ask), BATCH_SIZE):
                batch = ask[start:start + BATCH_SIZE]
                if start:
                    await _sleep(_GAP_S)
                found, why, unreachable = await _ask(client, batch)
                for doi in batch:
                    if found is None:
                        out[doi] = _not_checked(why)
                    elif doi in found:
                        out[doi] = _verdict(found[doi])
                    else:
                        out[doi] = _not_checked("Crossref has no record of this DOI")
                if unreachable:
                    for doi in ask[start + BATCH_SIZE:]:
                        out[doi] = _not_checked(why)
                    break
    except Exception as e:  # noqa: BLE001 -- a lookup never stops a quest
        for doi in ask:
            out.setdefault(doi, _not_checked(f"the lookup failed ({type(e).__name__})"))
    return out


def _parts(entry: Any) -> tuple[dict[str, Any], bool]:
    """An entry's metadata, and whether it is a literature entry at all (a dict, or a RetrievedDoc)."""
    if isinstance(entry, dict):
        return dict(entry.get("metadata") or {}), True
    meta = getattr(entry, "metadata", None)
    return (dict(meta), True) if isinstance(meta, dict) else ({}, False)


def _with_meta(entry: Any, meta: dict[str, Any]) -> Any:
    if isinstance(entry, dict):
        return {**entry, "metadata": meta}
    try:
        return type(entry)(content=getattr(entry, "content", ""), metadata=meta)
    except Exception:  # noqa: BLE001
        return entry


def _source_key(meta: dict[str, Any], content: str) -> str:
    """The source's identity: its DOI, else its link, else its title, else a hash of its opening text."""
    for k in ("doi", "url", "source_url", "title"):
        v = str(meta.get(k) or "").strip().lower()
        if v:
            return f"{k}:{v}"
    return "text:" + hashlib.sha256((content or "")[:500].encode("utf-8")).hexdigest()


def _content(entry: Any) -> str:
    return str((entry.get("content") if isinstance(entry, dict) else getattr(entry, "content", "")) or "")


def _norm_title(text: Any) -> str:
    t = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii").lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def _first_author(meta: dict[str, Any]) -> str:
    """The family name of the paper's first author when its metadata states one, else ""."""
    a = meta.get("authors") or meta.get("author") or ""
    if isinstance(a, (list, tuple)):
        a = a[0] if a else ""
    if isinstance(a, dict):
        a = a.get("family") or a.get("name") or ""
    a = str(a).split(";")[0].split(" and ")[0].strip()
    if "," in a:
        a = a.split(",")[0]
    else:
        a = a.split()[-1] if a.split() else ""
    return _norm_title(a)


def says_private(meta: dict[str, Any], content: Any) -> bool:
    """Whether a supplied document says at its start, in its title or in its file's name that it is not to be passed on
    (:data:`_PRIVATE_RE`)."""
    return any(_PRIVATE_RE.search(re.sub(r"[\s_]+", " ", str(t or "")[:4000]))
               for t in (content, meta.get("title"), Path(str(meta.get("path") or "")).name))


def _own_titles(meta: dict[str, Any], content: str) -> list[str]:
    """The titles a person's paper may go by: its metadata title (a local file's is its file name); only when it has
    none, the first line of its text (unless that is a page header)."""
    out = [str(meta.get("title") or "").strip()]
    if not out[0]:
        for line in (content or "").splitlines():
            line = line.strip().lstrip("#").strip()
            if line:
                if not _HEADER_RE.search(line):
                    out.append(line[:250])
                break
    return [t for t in dict.fromkeys(out) if len(_norm_title(t).split()) >= _MIN_TITLE_WORDS]


def _record_matches(item: dict[str, Any], title: str, author: str, year: int | None) -> bool:
    titles = item.get("title")
    if not isinstance(titles, list) or not titles:
        return False
    want = _norm_title(title).replace(" ", "")  # "U.S. trials" and "US trials" are one title
    # Publishers rename a retracted work "RETRACTED: <title>": that is the work itself, unlike a "Retraction: ..." notice.
    if want not in {_norm_title(re.sub(r"(?i)^\s*retracted\s*:\s*", "", str(t))).replace(" ", "") for t in titles}:
        return False
    if author:
        first = (item.get("author") or [None])[0]
        if not isinstance(first, dict) or _norm_title(first.get("family")) != author:
            return False
    if year:
        try:
            got = int(((item.get("issued") or {}).get("date-parts") or [[None]])[0][0])
        except (TypeError, ValueError, IndexError):
            return False
        if abs(got - year) > 1:  # a preprint and its journal version differ by a year at most
            return False
    return True


async def search_title(client: httpx.AsyncClient, query: str, fields: str) -> tuple[list[dict[str, Any]], str, bool]:
    """The five Crossref records of a work (:data:`TEXT_TYPES`) nearest to a title, with ``fields``, and the rest of what
    :func:`_works` says."""
    items, why, unreachable = await _works(client, {
        "query.bibliographic": query, "filter": ",".join(f"type:{t}" for t in TEXT_TYPES), "rows": "5", "select": fields})
    return items or [], why, unreachable


async def find_doi_by_title(
    client: httpx.AsyncClient, titles: list[str], author: str = "", year: int | None = None,
) -> tuple[str, str, bool]:
    """``(doi, why, unreachable)``: the DOI of the one Crossref record that is this paper, or "" and why there is
    none; ``unreachable`` as in :func:`_works`."""
    found: set[str] = set()
    for title in titles:
        items, why, unreachable = await search_title(client, f"{title} {author}".strip(), "DOI,title,author,issued")
        if why:
            return "", why, unreachable
        found |= {d for d in (normalize_doi(i.get("DOI")) for i in items if _record_matches(i, title, author, year)) if d}
        if found:
            break
        await _sleep(_GAP_S)
    if len(found) == 1:
        return next(iter(found)), "", False
    return "", (NO_TITLE_MATCH if not found else "several records match this title, so none is taken"), False


async def _dois_for_own_papers(
    wanted: list[tuple[int, dict[str, Any], str]], transport: httpx.AsyncBaseTransport | None,
) -> dict[int, tuple[str, str]]:
    """``{index: (doi, why)}`` for the papers the person supplied (``wanted``: index, metadata, content). One request
    at a time, so the public pool is never over-asked; after Crossref cannot be reached no more are sent."""
    out: dict[int, tuple[str, str]] = {}
    if not wanted:
        return out
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_S, transport=transport, follow_redirects=True,
                                     headers={"User-Agent": _USER_AGENT}) as client:
            stopped = ""
            asked = 0
            for i, meta, content in wanted:
                titles = _own_titles(meta, content)
                if says_private(meta, content):
                    out[i] = ("", PRIVATE)
                elif stopped:
                    out[i] = ("", stopped)
                elif not titles:
                    out[i] = ("", "this paper has no title to look up")
                elif asked >= _MAX_TITLE_LOOKUPS:
                    out[i] = ("", "too many papers to look up by title in one pass")
                else:
                    if asked:
                        await _sleep(_GAP_S)
                    asked += 1
                    try:
                        year = int(str(meta.get("year") or "")[:4]) or None
                    except ValueError:
                        year = None
                    doi, why, unreachable = await find_doi_by_title(client, titles, _first_author(meta), year)
                    out[i] = (doi, why)
                    if unreachable:
                        stopped = why
    except Exception as e:  # noqa: BLE001 -- a lookup never stops a quest
        for i, _m, _c in wanted:
            out.setdefault(i, ("", f"the lookup failed ({type(e).__name__})"))
    return out


async def check_literature(
    entries: list[Any], *, transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """``entries`` with ``metadata["retraction"]`` set on each one not yet looked up (or not answered last time), and
    one record row per source looked up now. New entries replace the changed ones: the caller's (a checkpoint's
    literature) are never changed in place. Never raises."""
    try:
        pending: list[tuple[int, dict[str, Any], str]] = []
        for i, entry in enumerate(entries):
            meta, ok = _parts(entry)
            if not ok or meta.get("retraction") not in (None, NOT_CHECKED):
                continue
            pending.append((i, meta, normalize_doi(meta.get("doi"))))
        if not pending:
            return list(entries), []
        # A paper the person supplied has no DOI: find it by title (kept apart, never as the paper's own ``doi``).
        by_title = await _dois_for_own_papers(
            [(i, m, _content(entries[i])) for i, m, doi in pending
             if not doi and not str(m.get("doi") or "").strip() and m.get("source") in _OWN_SOURCES], transport)
        pending = [(i, m, doi or by_title.get(i, ("", ""))[0]) for i, m, doi in pending]
        answers = await check_dois([doi for _i, _m, doi in pending if doi], transport=transport)
        out = list(entries)
        rows: list[dict[str, Any]] = []
        for i, meta, doi in pending:
            if doi:
                answer = answers.get(doi) or _not_checked("the lookup gave no answer")
            elif str(meta.get("doi") or "").strip():
                answer = _not_checked(_UNREADABLE_DOI)  # a DOI is there: never "no DOI"
            elif i in by_title:
                answer = _not_checked(by_title[i][1] or NO_TITLE_MATCH)  # looked for by title: never "no DOI"
            else:
                answer = {"status": NO_DOI, "why": "no DOI to look up", "notices": []}
            meta["retraction"] = answer["status"]
            if doi and i in by_title:
                meta["retraction_doi"] = doi
            else:
                meta.pop("retraction_doi", None)
            if answer["status"] == RETRACTED:
                meta["retraction_note"] = answer["why"]
            else:
                meta.pop("retraction_note", None)
            out[i] = _with_meta(entries[i], meta)
            title = " ".join(str(meta.get("title") or meta.get("url") or "").split())
            if meta.get("title_from_file") and (doi or meta.get("doi")):
                # A file name is not the work's title: the DOI names the work, the file name where the person put it.
                title = f"DOI {doi or meta.get('doi')} (the file {title})"
            rows.append({"source": _source_key(meta, _content(entries[i])), "title": title[:200],
                         "doi": doi or str(meta.get("doi") or ""), "status": answer["status"], "why": answer["why"],
                         "notices": answer.get("notices") or []})
        return out, rows
    except Exception:  # noqa: BLE001 -- a lookup never stops a quest
        return list(entries), []


def summary_line(rows: list[dict[str, Any]]) -> str:
    """The one plain line ``run.log`` gets for a lookup, "" when nothing was looked up."""
    if not rows:
        return ""
    by = {s: [r for r in rows if r.get("status") == s] for s in (RETRACTED, NOT_RETRACTED, NOT_CHECKED, NO_DOI)}
    # arXiv preprints are not sent (Crossref holds none): said apart, so they never hide why the others failed.
    arxiv = [r for r in by[NOT_CHECKED] if r.get("why") == ARXIV_WHY]
    by[NOT_CHECKED] = [r for r in by[NOT_CHECKED] if r.get("why") != ARXIV_WHY]
    looked = len(rows) - len(by[NO_DOI]) - len(arxiv)
    n_none = len(by[NO_DOI])
    tail = f"; {n_none} without a DOI {'was' if n_none == 1 else 'were'} not looked up" if n_none else ""
    if arxiv:
        tail += f"; {len(arxiv)} arXiv preprint{'s' if len(arxiv) != 1 else ''} not looked up (Crossref holds none)"
    if not looked:
        return f"No source had a DOI that Crossref could check for retractions ({len(rows)} source(s))"
    reasons = Counter(str(r.get("why") or "no answer") for r in by[NOT_CHECKED])
    reason = ""
    if reasons:
        reason = f" ({'mostly: ' if len(reasons) > 1 else ''}{reasons.most_common(1)[0][0]})"
    if len(by[NOT_CHECKED]) == looked:
        return f"Could not check {looked} source{'s' if looked != 1 else ''} for retractions{reason}{tail}"
    parts: list[str] = []
    if by[RETRACTED]:
        titles = "; ".join(str(r.get("title") or "?")[:80] for r in by[RETRACTED][:3])
        more = f"; and {len(by[RETRACTED]) - 3} more" if len(by[RETRACTED]) > 3 else ""
        parts.append(f"{len(by[RETRACTED])} retracted ({titles}{more})")
    if by[NOT_CHECKED]:
        parts.append(f"{len(by[NOT_CHECKED])} could not be checked{reason}")
    if by[NOT_RETRACTED]:
        parts.append(f"{len(by[NOT_RETRACTED])} not retracted" if parts else "none retracted")
    return f"Checked {looked} source{'s' if looked != 1 else ''} for retractions: {', '.join(parts)}{tail}"


def is_retracted(meta: dict[str, Any] | None) -> bool:
    return bool(meta) and (meta or {}).get("retraction") == RETRACTED


def apply_to_claims(
    claims: list[dict[str, Any]],
    sources: dict[str, tuple[dict[str, Any], str]],
    citing: dict[str, list[str]] | None = None,
    same: Callable[[str, str], bool] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """``claims`` with every claim the check grounded in a retracted source (``basis`` ``citation``) made
    ``unsupported``, and how many were changed or added. With ``citing`` (label -> the paper's sentences that cite it)
    and ``same`` (whether a claim and a sentence state one thing), a sentence that cites a retracted source and that no
    claim already marks unsupported is added as an unsupported claim too: a retracted work is not to be cited at all,
    whatever else backs the sentence. The caller's claims are not changed in place."""
    retracted = {label: meta for label, (meta, _text) in sources.items() if is_retracted(meta)}
    if not retracted:
        return claims, 0
    out = [dict(c) for c in claims]
    changed = 0

    def why(label: str) -> str:
        note = str(retracted[label].get("retraction_note") or "").strip()
        return f"[{label}] has been retracted" + (f": {note}" if note else "")

    for claim in out:
        label = str(claim.get("citation_index"))
        if claim.get("basis") != "citation" or label not in retracted:
            continue
        claim.update(basis="unsupported", quote="", evidence=why(label) + "; it cannot support a claim",
                     said="The source it cites has been retracted.")
        changed += 1
    if citing and same:
        def bare(text: str) -> str:
            return " ".join(_CITATION_RE.sub(" ", text).split()).strip(" .").lower()

        added: set[str] = set()  # a sentence citing two retracted sources is added once
        for label in retracted:
            for sentence in citing.get(label) or []:
                if bare(sentence) in added or any(
                        c.get("basis") == "unsupported"
                        and (same(str(c.get("claim") or ""), sentence) or bare(str(c.get("claim") or "")) == bare(sentence))
                        for c in out):
                    continue
                added.add(bare(sentence))
                out.append({"claim": sentence, "basis": "unsupported",
                            "citation_index": int(label) if label.isdigit() else label, "quote": "",
                            "evidence": why(label) + "; remove the citation",
                            "said": "The source it cites has been retracted."})
                changed += 1
    return out, changed


def retracted_in_record(fi_dir: Path) -> list[str]:
    """The titles of the sources ``.fi/literature_queries.json`` records as retracted, over every literature pass."""
    try:
        data = json.loads((Path(fi_dir) / "literature_queries.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = data.get("entries") if isinstance(data, dict) else None
    seen: dict[str, str] = {}
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or entry.get("stage") != "retractions":
            continue
        for row in entry.get("sources") or []:
            if isinstance(row, dict) and row.get("status") == RETRACTED:
                key = str(row.get("source") or row.get("title") or "")
                seen.setdefault(key, str(row.get("title") or row.get("doi") or "a source"))
    return list(seen.values())
