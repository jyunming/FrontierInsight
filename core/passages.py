"""Relevance-ranked passage selection over fetched full text.

A quest's fetched corpus is often many documents of tens of KB each — far
more than fits in any single node's prompt. Rather than truncate each
document to its first N characters (which is usually just the abstract +
page nav), we chunk it and keep the passages most relevant to the quest's
question, so the writer and plotter see the *relevant* content, not the
*first* content. This is the Retrieval -> Contextual-Summarisation idea
from PaperQA2, scoped to a single document at prompt-build time.

Ranking uses a dependency-free lexical term-overlap score by default, and
sentence-transformer embedding cosine when ``mode`` selects it (the model
is loaded lazily and cached for the process, so quests with no long text to
select never pay for it). Either way the chosen passages are returned in
original document order, with the leading chunk (title + abstract) always
kept for orientation, so the reading flow the LLM sees stays coherent.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

_log = logging.getLogger("frontier_insight.passages")

# Separator inserted between non-adjacent kept passages so the LLM can see
# that text was elided between them.
_GAP = "\n\n[...]\n\n"

# Common English function words — dropped from the relevance query so a
# chunk isn't ranked highly just for containing "the" / "of" / "and".
# Deliberately KEEPS scientific content words (results / effect / study /
# association / etc.): they are load-bearing in research queries and dropping
# them was hiding the very passages a literature scan needs.
_STOPWORDS = frozenset(
    """a an the of to in on for and or but with without within into from by as
    at is are was were be been being this that these those it its their his her
    our your they we you he she how why what which when where who whom whose can
    could may might will would shall should do does did done has have had not no
    nor than then so such over under between among across per via about against
    during before after above below up down out off only own same other more
    most some any all each both few many much several""".split()
)


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def _content_terms(s: str) -> set[str]:
    return {t for t in _tokens(s) if len(t) > 2 and t not in _STOPWORDS}


def chunk_text(text: str, *, chunk_chars: int = 1200) -> list[str]:
    """Split ``text`` into ~``chunk_chars`` chunks, packing whole paragraphs
    greedily and hard-splitting any paragraph longer than the window.
    Order is preserved."""
    text = (text or "").strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()] or [text]
    chunks: list[str] = []
    cur = ""
    for p in paras:
        while len(p) > chunk_chars:  # hard-split an over-long paragraph
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:chunk_chars])
            p = p[chunk_chars:]
        if not cur:
            cur = p
        elif len(cur) + 2 + len(p) <= chunk_chars:
            cur += "\n\n" + p
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


_EMBED_MODEL = None
_EMBED_TRIED = False


def _embed_model():
    """Lazily load + cache the sentence-transformer model, or None when it's
    unavailable.

    ``FI_OFFLINE`` does NOT skip the model — it used to, which was a real
    regression relative to ``core.knowledge``'s own offline path: that one
    (``_apply_offline_env``) sets ``HF_HUB_OFFLINE`` / ``TRANSFORMERS_OFFLINE``
    and still loads the embedding + reranker weights from the local HF
    cache with zero network calls, so literature ranking keeps its semantic
    half even air-gapped. Skill-relevance ranking (``core.skills.layers``)
    reuses this same function, so bailing to lexical-only here was throwing
    away semantic matching for BOTH callers whenever the one env var anyone
    sets for "offline" is ``FI_OFFLINE`` — which is the common case, since
    that is the name documented everywhere else in this codebase.

    Those two HF vars are set here too (not just left to ``core.knowledge``)
    because this module has no dependency on ``core.knowledge`` and must not
    gain one — a quest with ``knowledge.enabled: false`` never builds a
    ``KnowledgeConfig``, so ``_apply_offline_env`` never runs, and skill
    selection (which is independent of the knowledge layer) would otherwise
    be the one caller left exposed to a network-dependent load attempt on
    an air-gapped box. Setting them is idempotent and safe to repeat: once
    ``HF_HUB_OFFLINE`` is "1" from either path, setting it to "1" again is a
    no-op, so there is no fleet-lock / divergent-config class of problem to
    replicate here the way ``core.knowledge`` has to.
    """
    global _EMBED_MODEL, _EMBED_TRIED
    if _EMBED_TRIED:
        return _EMBED_MODEL
    _EMBED_TRIED = True
    # Parse FI_OFFLINE the same way the rest of the codebase does, so
    # FI_OFFLINE=0 / false does NOT disable embeddings.
    if os.environ.get("FI_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        _log.info(
            "passages: FI_OFFLINE set — loading all-MiniLM-L6-v2 from the "
            "local HF cache only (HF_HUB_OFFLINE=1); falls back to lexical "
            "ranking if it isn't cached"
        )
    try:
        from sentence_transformers import SentenceTransformer
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        _log.info("passages: loaded all-MiniLM-L6-v2 for semantic ranking")
    except Exception as e:  # noqa: BLE001 — best-effort; lexical fallback
        _log.info("passages: embeddings unavailable (%s); using lexical ranking", e)
        _EMBED_MODEL = None
    return _EMBED_MODEL


_EMBED_REPO = "sentence-transformers/all-MiniLM-L6-v2"


def _hf_cache_dirs() -> list[Path]:
    """Where a downloaded copy of the model can be, in the order the Hugging Face libraries look (plus
    ``FI_MODELS_DIR``, which FI turns into ``HF_HOME``; see ``core.knowledge._apply_offline_env``)."""
    env = os.environ.get
    out: list[Path] = []
    for v in (env("HF_HUB_CACHE"), env("HUGGINGFACE_HUB_CACHE")):
        if v:
            out.append(Path(v).expanduser())
    for home in (env("HF_HOME"), env("FI_MODELS_DIR")):
        if home:
            out.append(Path(home).expanduser() / "hub")
    xdg = env("XDG_CACHE_HOME")
    out.append((Path(xdg).expanduser() if xdg else Path.home() / ".cache") / "huggingface" / "hub")
    return out


def embed_model_cached() -> tuple[bool, str]:
    """Whether the embedding model can be used, read from what is on disk only: the package is importable (looked
    up, not imported -- importing it loads torch) and a downloaded copy of all-MiniLM-L6-v2 is in a model cache.
    No network and nothing loaded; ``fi --doctor`` (the quick one) uses this, ``fi --doctor --deep`` loads it.
    Returns ``(usable, what was found)``."""
    import importlib.util

    try:
        if importlib.util.find_spec("sentence_transformers") is None:
            return False, "sentence-transformers is not installed"
    except (ImportError, ValueError):
        return False, "sentence-transformers is not installed"
    folder = "models--" + _EMBED_REPO.replace("/", "--")
    for cache in _hf_cache_dirs():
        snaps = cache / folder / "snapshots"
        try:
            if any(p.is_file() for p in snaps.glob("*/config.json")):
                return True, f"all-MiniLM-L6-v2 downloaded ({cache})"
        except OSError:
            continue
    st_home = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
    legacy = (Path(st_home).expanduser() if st_home else Path.home() / ".cache" / "torch" / "sentence_transformers")
    if (legacy / _EMBED_REPO.replace("/", "_") / "config.json").is_file():
        return True, f"all-MiniLM-L6-v2 downloaded ({legacy})"
    return False, "all-MiniLM-L6-v2 is not downloaded yet (the first quest downloads it, about 90 MB)"


def _embed_scores(chunks: list[str], query: str) -> list[float] | None:
    model = _embed_model()
    if model is None:
        return None
    try:
        import numpy as np
        vecs = model.encode([query] + chunks, normalize_embeddings=True)
        q, cs = vecs[0], vecs[1:]
        return [float(np.dot(q, c)) for c in cs]
    except Exception as e:  # noqa: BLE001 — fall back to lexical
        _log.info("passages: embedding scoring failed (%s); lexical fallback", e)
        return None


def _lexical_scores(chunks: list[str], query: str) -> list[float]:
    """Term-overlap score per chunk: distinct query terms present dominate,
    with a length-normalised term-frequency tie-breaker."""
    qterms = _content_terms(query)
    if not qterms:
        return [0.0] * len(chunks)
    scores: list[float] = []
    for ch in chunks:
        toks = _tokens(ch)
        if not toks:
            scores.append(0.0)
            continue
        tf = Counter(t for t in toks if t in qterms)
        distinct = len(tf)
        density = sum(tf.values()) / math.sqrt(len(toks))
        scores.append(distinct + 0.1 * density)
    return scores


def _minmax(xs: list[float]) -> list[float]:
    lo, hi = min(xs), max(xs)
    return [(x - lo) / (hi - lo) for x in xs] if hi > lo else [0.0] * len(xs)


# Embedding weight in the hybrid blend — semantic recall leads, lexical
# overlap keeps exact-term precision (a number/keyword that must literally
# appear). Tuned conservatively; lexical never fully drowned out.
_HYBRID_EMBED_WEIGHT = 0.65


def _hybrid_scores(chunks: list[str], query: str) -> list[float]:
    """Blend min-max-normalised embedding cosine with lexical overlap, so a
    passage is ranked highly when it is semantically on-topic OR carries the
    exact query terms. Falls back to pure lexical when no embedding model is
    available (not installed, load failed, or ``FI_OFFLINE``)."""
    emb = _embed_scores(chunks, query)
    lex = _lexical_scores(chunks, query)
    if emb is None:
        return lex
    e, l = _minmax(emb), _minmax(lex)
    w = _HYBRID_EMBED_WEIGHT
    return [w * e[i] + (1.0 - w) * l[i] for i in range(len(chunks))]


def rank_by_relevance(texts: list[str], query: str) -> list[float]:
    """Each text's lexical relevance to ``query``, scored as the passage
    ranking scores chunks below. For a caller that must choose WHOLE items —
    one branch of a result set, say — rather than an excerpt of a single
    document, and so cannot go through :func:`select_relevant_excerpt`."""
    return _lexical_scores(list(texts), query)


#: The most of one source's text that is chunked and ranked for a prompt (about 250 chunks).
MAX_RANKED_CHARS = 300_000


# A number as a whole: its sign, its digits, its decimals and its exponent, never part of a word, a longer number or a
# power (``x10``, ``10.5`` and ``10^3`` hold no ``10``; ``3.0e-5`` holds no ``3.0``). A number whose sign cannot be
# told (``x-12.5``, ``12.5-3.0``, ``10^-12``: a hyphen, an operator or an exponent) is not read at all, rather than
# read without its sign.
_NUMBER_RE = re.compile(
    r"(?<![\w.^])(?<!\w[-−+])(?<!\^[-−+])([-−+]?)(\d+(?:\.\d+)?(?:[eE][-−+]?\d+)?)(?![\w^]|\.\d)")


def number_tokens(text: str) -> list[str]:
    """The numbers ``text`` writes, each whole, a minus sign kept (``−`` read as ``-``) and a plus sign dropped."""
    return [("-" if sign in "-−" and sign else "") + digits.replace("−", "-") for sign, digits in _NUMBER_RE.findall(text or "")]


def _same_number(cited: str, written: str) -> bool:
    """Whether a source writing ``written`` writes the number ``cited``: the same number, or the same decimal written
    to more places (4.831 for 4.8317); never one with another sign or exponent."""
    if cited == written:
        return True
    plain = re.fullmatch(r"-?\d+\.\d+", cited) and re.fullmatch(r"-?\d+\.\d+", written)
    return bool(plain) and written.startswith(cited)


#: The heading of an abstract, looked for in the first pages of a text only.
_ABSTRACT = re.compile(r"(?im)^[\W_]*abstract\b")
_FRONT_CHARS = 12_000


def _head(content: str, chunks: list[str]) -> list[int]:
    """The passages always shown: the first, which holds a paper's title and abstract; or, where a title page comes before
    the abstract (a thesis, a report), the passage the abstract begins in and the one after it."""
    m = _ABSTRACT.search(content[:_FRONT_CHARS])
    words = content[m.end():m.end() + 200].split()[:6] if m else []  # the heading itself may end the passage before
    at = next((i for i, c in enumerate(chunks) if words and " ".join(words) in " ".join(c.split())), 0)
    return [i for i in (at, at + 1) if i < len(chunks)] if at else [0]


def select_relevant_excerpt(
    content: str,
    query: str,
    *,
    budget_chars: int = 4000,
    chunk_chars: int = 1200,
    mode: str = "auto",
    numbers: Sequence[str] = (),
    holds: Sequence[Callable[[str], bool]] = (),
) -> str:
    """Return up to ``budget_chars`` of the passages in ``content`` most
    relevant to ``query``, in original document order (reading flow
    preserved). The head (title + abstract, :func:`_head`) is always kept for
    orientation. Falls back to ``content[:budget_chars]`` when there's
    nothing to rank — short content, no query, or a single chunk.

    ``numbers``: numbers as :func:`number_tokens` reads them (``"1.25"``,
    ``"-3"``, ``"2e-5"``); for each one no chosen passage has yet, the
    best-ranked passage that writes it (:func:`_same_number`) and still fits
    is chosen first.

    ``holds``: tests of a passage, each for one stretch of text the caller has found in ``content`` and must show (a
    passage a reader quoted); for each, the best-ranked passage it accepts that still fits is chosen before the numbers'.

    ``mode``: ``"auto"`` (default — hybrid when a sentence-transformer model
    loads, else lexical), ``"hybrid"`` (blend of embedding cosine + lexical
    overlap), ``"embed"`` (pure cosine, lexical fallback), or ``"lexical"``
    (fast, dependency-free term overlap)."""
    content = content or ""
    if not query or not query.strip() or len(content) <= budget_chars:
        return content[:budget_chars]
    # Ranked over the first MAX_RANKED_CHARS: a source's whole text can now be megabytes (a book read to the end), and
    # every chunk is embedded on every prompt. A paper fits well inside; only a long book's later chapters go unranked.
    chunks = chunk_text(content[:MAX_RANKED_CHARS], chunk_chars=chunk_chars)
    if len(chunks) <= 1:
        return content[:budget_chars]

    scores: list[float] | None = None
    if mode in ("auto", "hybrid"):
        scores = _hybrid_scores(chunks, query)
    elif mode == "embed":
        scores = _embed_scores(chunks, query)
    if scores is None:
        scores = _lexical_scores(chunks, query)

    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    chosen: set[int] = set()  # always keep the head (title + abstract) for orientation
    total = -len(_GAP)
    for i in _head(content, chunks):
        if not chosen or total + len(chunks[i]) + len(_GAP) <= budget_chars:
            chosen.add(i)
            total += len(chunks[i]) + len(_GAP)
    # For each number the caller names, the best-ranked passage holding it goes in before any passage picked for its
    # words alone: a number a sentence cites sits in a table or a list of values that shares few words with the
    # sentence, and ranking by words left one real source's table value out while keeping its caption.
    def take(i: int) -> bool:
        nonlocal total
        if i in chosen or total + len(chunks[i]) + len(_GAP) > budget_chars:
            return False
        chosen.add(i)
        total += len(chunks[i]) + len(_GAP)
        return True

    for test in holds:
        hits = [i for i in order if test(chunks[i])]
        if not any(i in chosen for i in hits):
            next((i for i in hits if take(i)), None)
    if numbers:
        held = [number_tokens(c) for c in chunks]
        # The longest numbers first: 4.8317 is in few passages and says which one is meant, 10 is in many.
        # Ties keep the caller's order, so the same sentences always bring in the same passages.
        for number in sorted(dict.fromkeys(numbers), key=lambda n: -len(re.sub(r"\D", "", n))):
            hits = [i for i in order if any(_same_number(number, t) for t in held[i])]
            # Already shown (the head has it, or an earlier number's passage), or the best-ranked one that fits.
            if not any(i in chosen for i in hits):
                next((i for i in hits if take(i)), None)
    for i in order:
        take(i)
    out = _GAP.join(chunks[i] for i in sorted(chosen))
    return out[:budget_chars]
