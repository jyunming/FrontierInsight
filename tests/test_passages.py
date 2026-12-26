"""Tests for relevance-ranked passage selection (core/passages.py).

All deterministic + offline: the lexical ranker needs no model or network.
"""

import os

import pytest

from core.passages import chunk_text, select_relevant_excerpt, _lexical_scores


def test_chunk_text_packs_paragraphs_and_preserves_order() -> None:
    text = "First para.\n\nSecond para.\n\nThird para."
    chunks = chunk_text(text, chunk_chars=20)
    # Each para is < 20 chars but packing two would exceed it → one per chunk.
    assert chunks == ["First para.", "Second para.", "Third para."]


def test_chunk_text_hard_splits_overlong_paragraph() -> None:
    text = "x" * 2500  # single paragraph, no breaks
    chunks = chunk_text(text, chunk_chars=1000)
    assert [len(c) for c in chunks] == [1000, 1000, 500]
    assert "".join(chunks) == text


def test_chunk_text_empty() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_rank_by_relevance_orders_whole_items() -> None:
    """A caller that must keep or drop whole items — one branch of a result
    set, say — ranks them itself instead of excerpting one document."""
    from core.passages import rank_by_relevance

    texts = [
        "conditional major final size fraction by stratum, bootstrap iqr",
        "exact CTMC threshold probability and exact mean final size at N=100",
        "figure paths",
    ]
    scores = rank_by_relevance(texts, "exact CTMC threshold probability validation at N=100")
    assert scores[1] == max(scores)
    assert len(scores) == len(texts)
    # No query terms to match → no ranking signal, and no crash.
    assert rank_by_relevance(texts, "") == [0.0, 0.0, 0.0]


def test_select_relevant_surfaces_buried_passage() -> None:
    """The relevant passage sits past the first `budget` chars; selection
    must surface it where a naive first-N slice would miss it."""
    head = "Title: Greenspace and Health\n\n" + (
        "Generic framing about cities and wellbeing. " * 60   # pushes finding past 2000
    )
    finding = (
        "\n\nResults: the hazard ratio for all-cause mortality was 0.96 per "
        "0.1 NDVI increase and systolic blood pressure fell 2.3 mmHg.\n\n"
    )
    tail = "Unrelated methodological caveats and acknowledgements. " * 40
    content = head + finding + tail
    query = "all-cause mortality hazard ratio blood pressure NDVI"

    out = select_relevant_excerpt(content, query, budget_chars=2000, mode="lexical")
    assert "0.96 per 0.1 NDVI" in out and "2.3 mmHg" in out
    # The head (title/abstract) is kept for orientation.
    assert out.lstrip().startswith("Title: Greenspace")
    # And the naive first-N slice would NOT have contained the finding.
    assert "0.96 per 0.1 NDVI" not in content[:2000]


def _table_source() -> str:
    """A source whose table of values shares few words with a sentence citing one of them, while prose passages share
    many: the shape of a real source whose table value was left out of the claim check's excerpt."""
    # Each prose paragraph nearly fills a passage, so the table is a passage of its own.
    paragraphs = [
        (f"Section {i}. The damping ratio of the coupled oscillator at its usual operating point is bounded by "
         f"the damping constant, as the damping analysis of the spring shows. " * 8)[:1180]
        for i in range(8)
    ]
    # Too long to be taken only to fill the room the prose leaves.
    levels = [f"0.{i:02d}" for i in range(1, 31)]
    ratios = ["4.9102", "4.8317", "4.7765"] + [f"1.{9000 - 17 * i}" for i in range(27)]
    table = "q\n" + "\n".join(levels) + "\nratio\n" + "\n".join(ratios) + "\nTable 2: computed values."
    return "\n\n".join(["Title: A made-up source", *paragraphs[:4], table, *paragraphs[4:]])


def test_cited_number_brings_its_passage_into_the_excerpt() -> None:
    content = _table_source()
    query = "The damping ratio at the usual operating point is 4.8317 [2]."
    words_only = select_relevant_excerpt(content, query, budget_chars=1500, mode="lexical")
    assert "4.8317" not in words_only  # ranked by words alone, the table loses to the prose
    out = select_relevant_excerpt(content, query, budget_chars=1500, mode="lexical", numbers=["4.8317"])
    assert "4.8317" in out and "4.9102" in out  # the whole table passage, so the reader sees the row
    assert len(out) <= 1500


def test_cited_decimal_finds_the_source_value_written_to_more_places() -> None:
    content = _table_source()
    out = select_relevant_excerpt(content, "damping is 4.831", budget_chars=1500, mode="lexical", numbers=["4.831"])
    assert "4.8317" in out


def test_number_the_source_lacks_changes_nothing() -> None:
    content = _table_source()
    query = "The damping ratio at the usual operating point is 4.8417 [2]."
    plain = select_relevant_excerpt(content, query, budget_chars=1500, mode="lexical")
    # A planted wrong value: nothing holds it, so the excerpt is the one ranked by words alone.
    assert select_relevant_excerpt(content, query, budget_chars=1500, mode="lexical", numbers=["4.8417"]) == plain
    # Nor is a number found inside a longer one: 317 is not 4.8317.
    assert select_relevant_excerpt(content, query, budget_chars=1500, mode="lexical", numbers=["571"]) == plain


def test_numbers_are_read_whole() -> None:
    from core.passages import _same_number, number_tokens

    assert number_tokens("cut by -12.5, then +12.5 and −3") == ["-12.5", "12.5", "-3"]
    assert number_tokens("rate 1e-3 and 3.0e-5; 2.5E+4") == ["1e-3", "3.0e-5", "2.5E+4"]
    # Part of a word, a longer number or a power is not a number of its own.
    assert number_tokens("x10 10.5 10^3 v2 10-12") == ["10.5", "10"]
    # A sign that cannot be told is not dropped: the number is not read at all.
    assert number_tokens("x-12.5 x−12.5 12.5−3.0 10^-12") == ["12.5"]
    assert _same_number("4.831", "4.8317") and not _same_number("4.8317", "4.831")
    assert not _same_number("12.5", "-12.5") and not _same_number("3.0", "3.0e-5") and not _same_number("1.25", "11.25")


def _three(a: str, b: str) -> str:
    return "\n\n".join(["H" * 70, a, b])


def test_a_number_with_another_sign_or_exponent_brings_nothing_in() -> None:
    words = "treatment reduced risk substantially " + "x" * 20
    content = _three(words, "Other result +12.5 " + "y" * 35)
    q = "treatment reduced risk by -12.5"
    kw = {"budget_chars": 150, "chunk_chars": 80, "mode": "lexical"}
    assert select_relevant_excerpt(content, q, numbers=["-12.5"], **kw) == select_relevant_excerpt(content, q, **kw)
    content = _three("Effect 3.0e-5 " + "x" * 30, "Table 3.0 " + "y" * 30)
    assert "Table 3.0" in select_relevant_excerpt(content, "Effect 3.0", numbers=["3.0"], **kw)


def test_a_number_already_shown_or_too_long_tries_the_next_passage() -> None:
    kw = {"chunk_chars": 80, "mode": "lexical"}
    # The best-ranked passage holding the number does not fit; a shorter one that holds it does.
    content = "\n\n".join(["H" * 70, "value 7.25 words words " + "w" * 50, "other " + "z" * 30, "7.25"])
    out = select_relevant_excerpt(content, "words value 7.25", budget_chars=130, numbers=["7.25"], **kw)
    assert out.endswith("7.25") and "words words" not in out
    # The head already shows it: nothing is pinned for it.
    content = "\n\n".join(["head 7.25 " + "H" * 60, "words " * 10, "table\n7.25 " + "t" * 60])
    q = "words 7.25"
    assert (select_relevant_excerpt(content, q, budget_chars=160, numbers=["7.25"], **kw)
            == select_relevant_excerpt(content, q, budget_chars=160, **kw))


def test_numbers_of_equal_length_keep_the_callers_order() -> None:
    content = "\n\n".join(["H" * 70, "12.34 " + "a" * 60, "56.78 " + "b" * 60])
    kw = {"budget_chars": 150, "chunk_chars": 80, "mode": "lexical"}
    assert "12.34" in select_relevant_excerpt(content, "x", numbers=["12.34", "56.78"], **kw)
    assert "56.78" in select_relevant_excerpt(content, "x", numbers=["56.78", "12.34"], **kw)


def test_select_relevant_degenerate_cases() -> None:
    content = "Some content here.\n\n" + ("more text. " * 100)
    # No query → first-N slice (back-compatible).
    assert select_relevant_excerpt(content, "", budget_chars=50) == content[:50]
    # Content already under budget → returned whole.
    assert select_relevant_excerpt("short", "query", budget_chars=500) == "short"
    # Whitespace-only query → first-N.
    assert select_relevant_excerpt(content, "   ", budget_chars=50) == content[:50]


def test_select_relevant_respects_budget() -> None:
    content = "head\n\n" + "\n\n".join(f"para {i} " + ("word " * 50) for i in range(20))
    out = select_relevant_excerpt(content, "para word", budget_chars=1000, mode="lexical")
    assert len(out) <= 1000


def test_lexical_scores_rank_query_terms() -> None:
    chunks = [
        "completely unrelated text about weather and sports",
        "mortality hazard ratio rose with air pollution exposure",
    ]
    scores = _lexical_scores(chunks, "mortality hazard ratio pollution")
    assert scores[1] > scores[0]
    # An empty query yields no signal.
    assert _lexical_scores(chunks, "") == [0.0, 0.0]


def test_stopwords_keep_scientific_terms() -> None:
    from core.passages import _content_terms
    terms = _content_terms("the study results show an effect and association")
    for w in ("study", "results", "effect", "association"):
        assert w in terms          # load-bearing scientific terms survive
    assert "the" not in terms and "and" not in terms  # function words dropped


def test_hybrid_surfaces_paraphrase_with_mocked_embedder(monkeypatch) -> None:
    pytest.importorskip("numpy")  # embedding scoring needs numpy (minimal CI lacks it)
    import core.passages as p

    class _Fake:
        def encode(self, texts, normalize_embeddings=True):
            import numpy as np
            # query + the paraphrase chunk share a direction; off-topic is orthogonal
            return np.array([[1.0, 0.0] if ("mortality" in t or "death rate" in t)
                             else [0.0, 1.0] for t in texts])

    monkeypatch.setattr(p, "_EMBED_TRIED", True)
    monkeypatch.setattr(p, "_EMBED_MODEL", _Fake())
    chunks = ["off-topic weather and sports coverage",
              "each rise in greenery cut the death rate among elders"]
    scores = p._hybrid_scores(chunks, "mortality")
    assert scores[1] > scores[0]   # paraphrase chunk wins via the embedding term


def test_fi_offline_sets_hf_cache_only_vars(monkeypatch) -> None:
    """FI_OFFLINE must not skip the model -- it must load it from the LOCAL
    cache with zero network calls, matching core.knowledge's own offline
    path. Asserting on HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE rather than on
    what _embed_model() returns: the return value depends on whether this
    machine happens to have all-MiniLM-L6-v2 already cached (it does on a
    dev box that has run a real quest; it won't in a fresh CI image), so
    asserting `is None` here would be asserting the wrong thing some of the
    time -- the env vars getting set is the one outcome FI_OFFLINE
    actually guarantees."""
    import core.passages as p
    monkeypatch.setenv("FI_OFFLINE", "1")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setattr(p, "_EMBED_TRIED", False)
    monkeypatch.setattr(p, "_EMBED_MODEL", None)
    p._embed_model()
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def test_hybrid_falls_back_to_lexical_when_embeddings_unavailable(monkeypatch) -> None:
    """Independent of *why* the model is unavailable (not cached, FI_OFFLINE
    with nothing cached, import failure, ...) -- once _embed_model() has
    settled on None, hybrid scoring must degrade to pure lexical rather than
    erroring or silently ranking everything equal."""
    import core.passages as p
    monkeypatch.setattr(p, "_EMBED_TRIED", True)
    monkeypatch.setattr(p, "_EMBED_MODEL", None)
    chunks = ["mortality rose sharply", "weather and sports"]
    assert p._hybrid_scores(chunks, "mortality") == p._lexical_scores(chunks, "mortality")


def test_a_stretch_the_caller_must_show_comes_in_before_the_ranking() -> None:
    """``holds``: a test for a stretch of text the caller found in the source (a passage a reader quoted) brings the best
    passage it accepts into the excerpt, though the query's words would leave it out; a test nothing passes changes
    nothing."""
    content = _table_source()
    query = "The damping ratio at the usual operating point [2]."
    plain = select_relevant_excerpt(content, query, budget_chars=1500, mode="lexical")
    assert "Table 2: computed values" not in plain
    out = select_relevant_excerpt(content, query, budget_chars=1500, mode="lexical",
                                  holds=[lambda chunk: "table 2: computed" in chunk.lower()])
    assert "Table 2: computed values" in out and len(out) <= 1500
    assert select_relevant_excerpt(content, query, budget_chars=1500, mode="lexical",
                                   holds=[lambda chunk: False]) == plain


def test_a_title_page_does_not_take_the_abstracts_place() -> None:
    """A thesis or a report opens with a title page and a licence: what is always shown is where its abstract begins."""
    page = "Growing Beans in Boxes\n\nA report of the garden school. " + "All rights reserved. " * 55
    abstract = "Abstract\n\nBeans in boxes were watered by hand. " + "The boxes stood in rows. " * 38
    more = "A quarter of the seeds never came up." + " The rest grew." * 60
    rest = "\n\n".join(f"Chapter {i}. " + "Watering cans and soil and light. " * 30 for i in range(30))
    text = "\n\n".join([page, abstract, more, rest])
    shown = select_relevant_excerpt(text, "watering cans soil light", budget_chars=6000, mode="lexical")
    assert "A quarter of the seeds never came up." in shown and "All rights reserved" not in shown
    plain = select_relevant_excerpt(rest, "watering cans soil light", budget_chars=6000, mode="lexical")
    assert plain.startswith("Chapter 0."), "without a heading the first passage stays the head"
