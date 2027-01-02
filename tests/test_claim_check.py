"""Tests for the claim-grounding stage (claim_check node + helpers).

Grounds each substantive paper claim to evidence (experiment / citation /
unsupported), writes a paper/claims.json + paper/CLAIMS.md ledger, and surfaces
unsupported claims to the reviewer so they force a bounded revise.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from core.config import (
    Config, EngineConfig, ExecutionConfig, KnowledgeConfig,
    OutputConfig, ProviderConfig,
)
from core.engine import Engine, _format_claim_grounding


def _engine(tmp_path: Path, *, claim_grounding: bool = True) -> Engine:
    cfg = Config(
        topic="overlay metrology",
        title="t",
        provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=1, review_loop=False,
                            claim_grounding=claim_grounding),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    )
    eng = Engine(cfg)
    eng.quest_root = tmp_path  # type: ignore[attr-defined]
    eng.fi_dir = tmp_path / ".fi"  # type: ignore[attr-defined]
    return eng


def _set_chat(eng: Engine, payload: str) -> None:
    async def fake_chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        return payload
    eng._chat = fake_chat  # type: ignore[assignment,method-assign]


# --- _format_claim_grounding ----------------------------------------------


def test_format_claim_grounding_empty() -> None:
    assert _format_claim_grounding({}) == "(claim grounding not run)"


def test_format_claim_grounding_flags_unsupported() -> None:
    g = {"grounded": 2, "total": 3, "summary": "mostly ok",
         "unsupported": ["the 40% speedup"]}
    out = _format_claim_grounding({"claim_grounding": g})
    assert "2/3" in out
    assert "the 40% speedup" in out
    # The reviewer is instructed to must-flag it.
    assert "must_flag_hits" in out and "revise" in out


def test_format_claim_grounding_clean() -> None:
    g = {"grounded": 3, "total": 3, "summary": "all grounded", "unsupported": []}
    out = _format_claim_grounding({"claim_grounding": g})
    assert "No unsupported claims" in out


# --- _node_claim_check ------------------------------------------------------


def _paper(tmp_path: Path, text: str = "# Paper\n\nWe find X.\n") -> str:
    p = tmp_path / "paper" / "paper.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_claim_check_disabled_is_passthrough(tmp_path: Path) -> None:
    eng = _engine(tmp_path, claim_grounding=False)
    state = {"topic": "t", "paper_md": _paper(tmp_path)}
    out = asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    assert out == {}
    assert not (tmp_path / "paper" / "claims.json").exists()


def test_claim_check_grounds_and_writes_ledger(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    _set_chat(eng, json.dumps({
        "claims": [
            {"claim": "Overlay error is 2.1 nm", "basis": "experiment",
             "citation_index": None, "evidence": "result_json overlay=2.1"},
            {"claim": "EUV outperforms DUV here", "basis": "citation",
             "citation_index": 1, "evidence": "ref 1 reports the same",
             "quote": "EUV overlay beat DUV overlay on every wafer"},
            {"claim": "This is the best method ever", "basis": "unsupported",
             "citation_index": None, "evidence": "no result or source backs it"},
            {"claim": "junk", "basis": "nonsense-basis", "evidence": ""},
        ],
        "summary": "Two of three grounded.",
    }))
    state = {
        "topic": "overlay", "paper_md": _paper(tmp_path),
        "analysis": {"key_findings": ["Overlay error is 2.1 nm"]},
        "result_json": {"overlay": 2.1},
        # One real reference so citation_index=1 is valid.
        "literature": [{"content": "In our fab, EUV overlay beat DUV overlay on every wafer.", "metadata": {
            "title": "EUV vs DUV overlay", "doi": "10.1/x", "source": "crossref"}}],
    }
    out = asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    g = out["claim_grounding"]
    assert g["total"] == 4 and g["grounded"] == 2
    assert g["unsupported"] == ["This is the best method ever", "junk"]
    # Unknown basis normalized to unsupported.
    assert g["claims"][3]["basis"] == "unsupported"
    # Ledger artifacts written next to the paper.
    ledger = json.loads((tmp_path / "paper" / "claims.json").read_text(encoding="utf-8"))
    assert ledger["grounded"] == 2
    claims_md = (tmp_path / "paper" / "CLAIMS.md").read_text(encoding="utf-8")
    assert "2 of 4" in claims_md
    assert "cite [1]" in claims_md  # citation basis shows its index


def test_the_claim_check_is_given_what_fi_told_the_writer(tmp_path: Path) -> None:
    """A true sentence ("one check could not be judged, the plan fixes no number for it") was called wrong, and then
    corrected, by a check that was never shown FI's record of it."""
    eng = _engine(tmp_path)
    (tmp_path / "needs").mkdir()
    (tmp_path / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "went_on_failing", "went_on": [
        {"name": "flow at zero slope", "unmeasured": "the plan fixes no number for it", "by": "automatic"}]}), encoding="utf-8")
    seen: list[str] = []

    async def chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        seen.append(prompt)
        return json.dumps({"claims": [], "summary": ""})
    eng._chat = chat  # type: ignore[assignment,method-assign]
    state = {"topic": "t", "paper_md": _paper(tmp_path), "analysis": {}, "result_json": {"q": 2.1}, "literature": []}
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    given = seen[0].split("WHAT FI TOLD THE WRITER ABOUT THIS STUDY (FI's own record", 1)[1]
    assert "flow at zero slope" in given and "fixes no number for it" in given


@pytest.mark.parametrize("ordered", [True, False])
def test_the_claim_check_is_given_what_the_commission_says_was_known_beforehand(tmp_path: Path, ordered: bool) -> None:
    """A paper said, as it was asked to, that a pilot had been seen before the rules were fixed; the check never saw who said
    so and called it unsupported, and the sentence was taken out."""
    eng = _engine(tmp_path)
    eng._commissioned = lambda: ordered  # type: ignore[method-assign]
    eng._commission_data = lambda: {  # type: ignore[method-assign]
        "scope": "Speeds below 2 are left out, because the pump stalls there.",
        "success": [{"condition": "the paper discloses what was known", "verify": "it says that a pilot was seen first"}]}
    seen: list[str] = []

    async def chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        seen.append(prompt)
        return json.dumps({"claims": [], "summary": ""})
    eng._chat = chat  # type: ignore[assignment,method-assign]
    state = {"topic": "t", "paper_md": _paper(tmp_path), "analysis": {}, "result_json": {"q": 2.1}, "literature": []}
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    head, _, given = seen[0].partition("WHAT WAS SAID OF THE STUDY BEFORE IT RAN")
    assert bool(given) is ordered
    if ordered:
        assert "a pilot was seen first" in given and "because the pump stalls there" in given
        assert "never for what the study did or found" in given


def test_claim_check_citation_without_valid_index_is_unsupported(tmp_path: Path) -> None:
    """A `citation` claim that points at no real reference (missing /
    non-numeric / out-of-range index) is downgraded to unsupported — a claim
    naming no source isn't grounded."""
    eng = _engine(tmp_path)
    _set_chat(eng, json.dumps({"claims": [
        {"claim": "A", "basis": "citation", "citation_index": None, "evidence": ""},
        {"claim": "B", "basis": "citation", "citation_index": 9, "evidence": ""},
        {"claim": "C", "basis": "citation", "citation_index": "x", "evidence": ""},
    ], "summary": ""}))
    # Only one real reference exists → index must be 1.
    state = {"topic": "t", "paper_md": _paper(tmp_path),
             "literature": [{"content": "x", "metadata": {
                 "title": "Only ref", "doi": "10.1/x", "source": "crossref"}}]}
    g = asyncio.run(eng._node_claim_check(state))["claim_grounding"]  # type: ignore[arg-type]
    assert g["grounded"] == 0
    assert sorted(g["unsupported"]) == ["A", "B", "C"]
    assert all(c["basis"] == "unsupported" and c["citation_index"] is None
               for c in g["claims"])


MCLACHLAN = (
    "Geometric integration using discrete gradients\n\n"
    "This paper discusses the discrete analogue of the gradient of a function and shows how "
    "discrete gradients can be used in the numerical integration of ordinary differential "
    "equations. The method applies to all Hamil-\ntonian, Poisson and gradient systems, and also "
    "to many dissipative systems (those with a known first integral or Lyapunov function)."
)


def _literature() -> list[dict]:
    return [
        {"content": MCLACHLAN, "metadata": {
            "title": "Geometric integration using discrete gradients", "doi": "10.1098/rsta.1999.0363",
            "source": "openalex"}},
        {"content": "An unrelated abstract about plasma echoes.", "metadata": {
            "title": "Vlasov simulation", "doi": "10.1/v", "source": "openalex"}},
        {"content": "Forum answer: explicit Euler adds energy to an undamped oscillator every step.", "metadata": {
            "title": "Energy of a damped oscillator grows", "url": "https://forum.example/q/1",
            "source": "web_search"}},
    ]


def test_a_citation_counts_only_with_a_quote_from_the_sources_text(tmp_path: Path) -> None:
    """The validation quest cited McLachlan et al. [2] for "the instability of
    explicit Euler methods in oscillatory systems"; its abstract never
    mentions Euler, and the check, which saw only titles, grounded it."""
    eng = _engine(tmp_path)
    _set_chat(eng, json.dumps({"claims": [
        {"claim": "Discrete gradients cover dissipative systems [1]", "basis": "citation", "citation_index": 1,
         "quote": "applies to all Hamiltonian, Poisson and gradient systems, and also to “many dissipative systems”"},
        {"claim": "Explicit Euler is unstable for oscillators [1]", "basis": "citation", "citation_index": 1,
         "quote": "explicit Euler methods are unstable in oscillatory systems"},
        {"claim": "Euler is conditionally stable [1]", "basis": "citation", "citation_index": 1},
        {"claim": "Too short a quote [1]", "basis": "citation", "citation_index": 1, "quote": "gradient"},
        {"claim": "Euler adds energy [W1]", "basis": "citation", "citation_index": "W1",
         "quote": "explicit Euler adds energy to an undamped oscillator ... every step"},
    ], "summary": ""}))
    state = {"topic": "t", "paper_md": _paper(tmp_path, "# P\n\nClaims [1] and [W1].\n"),
             "literature": _literature()}
    claims = asyncio.run(eng._node_claim_check(state))["claim_grounding"]["claims"]  # type: ignore[arg-type]
    assert [c["basis"] for c in claims] == ["citation", "unsupported", "unsupported", "unsupported", "citation"]
    assert "the quote is not in the text of [1]" in claims[1]["evidence"]
    assert "no quote from [1] given" in claims[2]["evidence"]
    assert claims[4]["citation_index"] == "W1"
    ledger = (tmp_path / "paper" / "CLAIMS.md").read_text(encoding="utf-8")
    assert 'quoted: "explicit Euler methods are unstable in oscillatory systems"' in ledger


def test_a_sentence_that_cites_its_source_is_left_to_the_citation_check(tmp_path: Path) -> None:
    """The claim check sees a few passages of a source and called sentences unsupported that the citation check, which
    reads the source, confirms. It looks up only what a sentence WITHOUT a citation takes from a source: nothing after it
    reads that. The claim check still judges what a citing sentence says of this study."""
    from core import paper_scope
    paper = ("# P\n\n## Results\n\nDiscrete gradients were proposed decades ago [1]. That work also covers friction. "
             "Our scheme uses the step of that work [1]. Smith [2019] proved that it converges.\n")
    _marked, table = paper_scope.mark(paper)
    at = {" ".join(p.passage.split())[:12]: i for i, p in table.items() if p.passage}
    cites, plain, own, year = at["Discrete gra"], at["That work al"], at["Our scheme u"], at["Smith [2019]"]
    eng = _engine(tmp_path)
    _set_chat(eng, json.dumps({"claims": [
        {"claim": "Discrete gradients were proposed decades ago", "basis": "citation", "citation_index": 1, "where": [cites]},
        {"claim": "That work also covers friction", "basis": "citation", "citation_index": 1, "where": [plain]},
        {"claim": "Discrete gradients are old and that work covers friction", "basis": "citation", "citation_index": 1,
         "quote": "friction is covered in every case", "where": [cites, plain]},
        {"claim": "The scheme uses the step of that work", "basis": "unsupported", "fault": "wording",
         "evidence": "the code uses a fixed step", "where": [own]},
        # one claim over a sentence that cites and one that does not, with no quote: the second is read by nobody else
        {"claim": "Discrete gradients are old and cover friction", "basis": "citation", "citation_index": 1,
         "where": [cites, plain]},
        # a year in brackets is no citation to the citation check, so it is none here
        {"claim": "Smith proved that it converges", "basis": "citation", "citation_index": 1, "where": [year]},
        # laid on a source the sentence does not cite: the citation check reads another one for it
        {"claim": "Discrete gradients were proposed decades ago", "basis": "citation", "citation_index": "W1", "where": [cites]},
    ], "summary": ""}))
    state = {"topic": "t", "paper_md": _paper(tmp_path, paper), "literature": _literature()}
    claims = asyncio.run(eng._node_claim_check(state))["claim_grounding"]["claims"]  # type: ignore[arg-type]
    assert [c["basis"] for c in claims] == ["citation"] + ["unsupported"] * 6, claims
    assert "no quote from [1] given" in claims[1]["evidence"] and "the quote is not in" in claims[2]["evidence"]
    assert claims[3]["evidence"] == "the code uses a fixed step"


def test_a_claim_over_sentences_that_cite_sources_of_their_own_is_left_to_the_citation_check(tmp_path: Path) -> None:
    """Before: one claim drawn over two sentences, the first citing [1] and the second [2], named one source and counted as
    unsupported ("no quote from [1] given"), though the citation check had read both sentences against their own sources and
    confirmed them; the paper's last line then told its reader that they are not supported."""
    from core import paper_scope
    paper = ("# P\n\n## Introduction\n\nDiscrete gradients were proposed decades ago [1]. Plasma echoes were simulated too [2]. "
             "They are well known.\n")
    _marked, table = paper_scope.mark(paper)
    at = {" ".join(p.passage.split())[:8]: i for i, p in table.items() if p.passage}
    one, two, plain = at["Discrete"], at["Plasma e"], at["They are"]
    eng = _engine(tmp_path)
    _set_chat(eng, json.dumps({"claims": [
        {"claim": "Discrete gradients are old; echoes were simulated", "basis": "citation", "citation_index": 1, "where": [one, two]},
        {"claim": "Both are old and well known", "basis": "citation", "citation_index": 1, "where": [one, two, plain]},
        {"claim": "Both are old", "basis": "citation", "citation_index": "W1", "where": [one, two]},
    ], "summary": ""}))
    state = {"topic": "t", "paper_md": _paper(tmp_path, paper), "literature": _literature()}
    claims = asyncio.run(eng._node_claim_check(state))["claim_grounding"]["claims"]  # type: ignore[arg-type]
    assert [c["basis"] for c in claims] == ["citation", "unsupported", "unsupported"], claims


# --- a formula the source and the paper render differently ------------------

# Allen & Lahodny 2012 as FI really stored it, trimmed to the passages that
# matter. One source, one sentence, two renderings of the same formula: the
# abstract writes the reproduction number "ℛ(0)" and the exponent as "( i )",
# and the full text writes the subscript broken onto its own line ("R\n0") and
# the exponent as a bare "i". The paper quoting it wrote "R0" and "^i". None of
# those is a substring of another, so the check called a verbatim quotation
# unsupported and two runs spent their whole review loop on it.
ALLEN_2012 = {
    "title": "Extinction thresholds in deterministic and stochastic epidemic models",
    "doi": "10.1080/17513758.2012.665502",
    "source": "openalex",
}
_ALLEN_TAIL = (
    " and i infectious individuals are introduced into a susceptible population, "
    "then the probability of a major outbreak is approximately "
)
# How four real quests quoted that sentence. Every one is a correct quotation.
ALLEN_QUOTES = {
    "R0, parenthesised exponent": "if R0 > 1" + _ALLEN_TAIL + "1-(1/R0)( i )",
    "R0, caret exponent": "In the case of a single infectious group, if R0 > 1"
                          + _ALLEN_TAIL + "1-(1/R0)^i",
    "LaTeX font command": r"if $\mathcal{R}(0)>1$" + _ALLEN_TAIL
                          + r"1-(1/$\mathcal{R}(0)$)( i )",
    "minus sign, bare exponent": "In the case of a single infectious group, if R0 > 1"
                                 + _ALLEN_TAIL + "1 − (1/R0)i.",
    "verbatim, script R": "In the case of a single infectious group, if ℛ(0)>1"
                          + _ALLEN_TAIL + "1-(1/ℛ(0))( i ).",
}
# And quotations that are NOT what the source says. Each changes exactly one
# thing the fold must never fold away.
ALLEN_FABRICATIONS = {
    "the exponent is a different number": "if R0 > 1" + _ALLEN_TAIL + "1-(1/R0)( 2 )",
    "the threshold is a different number": "if R0 > 2" + _ALLEN_TAIL + "1-(1/R0)^i",
    "the operator is a plus": "if R0 > 1" + _ALLEN_TAIL + "1+(1/R0)( i )",
    "the inequality is reversed": "if R0 < 1" + _ALLEN_TAIL + "1-(1/R0)^i",
    "the same tokens in another order": "then the probability of a major outbreak is "
        "approximately 1-(1/R0)( i ) if R0 > 1 and i infectious individuals are "
        "introduced into a susceptible population",
    "a word replaced by its translation": "The basic reproduction number, R0, one of the "
        "most well-known thresholds in deterministic epidemic theory, ამიტომ a disease "
        "outbreak if R0>1.",
    "invented outright": "the probability of a major outbreak is exactly one minus the "
        "reciprocal of the basic reproduction number in every stochastic epidemic model",
}


def _allen_text() -> str:
    return (Path(__file__).parent / "fixtures"
            / "claim_check_allen_lahodny_2012.txt").read_text(encoding="utf-8")


def test_a_formula_quoted_in_another_rendering_than_the_source_s_is_not_found() -> None:
    """A quote counts only as the source writes it. The source has this sentence with "ℛ(0)" and "( i )"; four real
    runs quoted it with "R0", "^i", a LaTeX font command or a bare exponent, and those are not found: allowing for the
    rendering also let quotations that say something else through ("10^3" read as "103", two words run into one). The
    quote as the source has it is found."""
    from core.engine import _quote_in_source

    text = _allen_text()
    flat = " ".join(text.split())
    assert "1-(1/ℛ(0))( i )" in flat
    for name, quote in ALLEN_QUOTES.items():
        assert _quote_in_source(quote, text) is (name == "verbatim, script R"), name


def test_a_mark_the_pdf_had_no_letter_for_is_no_part_of_a_quotation() -> None:
    """A stored source reads "a low square error \\x01MSE\\x02" where the page prints "(MSE)": four real papers lost a true
    citation, because a reader quotes the words and not the control characters."""
    from core.engine import _quote_in_source

    text = "it provides low depth\nof heat \x01DOH\x02\nand oven latitude \x01OL\x02 for the more iso-\nlated pans, in\x01sensitivity"
    assert _quote_in_source("it provides low depth of heat DOH and oven latitude OL for the more isolated pans", text)
    assert not _quote_in_source("it provides low depth of heat DOH and no oven latitude OL for the pans", text)
    assert not _quote_in_source("OL for the more isolated pans, insensitivity", text)  # two words stay two


def test_a_quotation_that_changes_the_mathematics_is_not_in_the_source() -> None:
    """The fold must buy nothing for a quote the source does not support: a
    changed number, a changed operator, a reordering, a translated word and an
    invention all stay rejected. If this test ever goes green the check has
    stopped protecting the paper from a fabricated citation."""
    from core.engine import _quote_in_source

    text = _allen_text()
    for name, quote in ALLEN_FABRICATIONS.items():
        assert not _quote_in_source(quote, text), name
    # The verbatim quotation, found, with exactly one number or operator changed: not found.
    verbatim = ALLEN_QUOTES["verbatim, script R"]
    assert _quote_in_source(verbatim, text)
    for was, now in (("( i )", "( 2 )"), ("ℛ(0)>1", "ℛ(0)>2"), ("1-(1/", "1+(1/"), ("ℛ(0)>1", "ℛ(0)<1")):
        assert verbatim.count(was) == 1, was
        assert not _quote_in_source(verbatim.replace(was, now), text), (was, now)


def test_the_grounding_accepts_the_real_quotation_and_rejects_the_fabricated_one(
    tmp_path: Path,
) -> None:
    """End to end through the node, on the stored source: the quotation as the source writes it is found; the same
    formula in another rendering, and one with a number changed, are not."""
    eng = _engine(tmp_path)
    _set_chat(eng, json.dumps({"claims": [
        {"claim": "The outbreak probability is 1 - (1/R0)^i [1]", "basis": "citation",
         "citation_index": 1, "quote": ALLEN_QUOTES["R0, parenthesised exponent"]},
        {"claim": "The same formula, quoted as the source writes it [1]", "basis": "citation",
         "citation_index": 1, "quote": ALLEN_QUOTES["verbatim, script R"]},
        {"claim": "The outbreak probability is 1 - (1/R0)^2 [1]", "basis": "citation",
         "citation_index": 1, "quote": ALLEN_FABRICATIONS["the exponent is a different number"]},
    ], "summary": ""}))
    state = {"topic": "t", "paper_md": _paper(tmp_path, "# P\n\nThe threshold [1].\n"),
             "literature": [{"content": _allen_text(), "metadata": ALLEN_2012}]}
    claims = asyncio.run(eng._node_claim_check(state))["claim_grounding"]["claims"]  # type: ignore[arg-type]
    assert [c["basis"] for c in claims] == ["unsupported", "citation", "unsupported"]
    assert "the quote is not in the text of [1]" in claims[0]["evidence"]
    assert "the quote is not in the text of [1]" in claims[2]["evidence"]


# --- what a source's text extraction does to its layout ---------------------
#
# Real stored sources, cut to the passage a real quotation was taken from, with
# their line breaks and stray spaces exactly as FI stored them. Every quotation
# in LAYOUT_QUOTES was called "not in the text of [N]" by a run whose source did
# contain it; every one in LAYOUT_MISQUOTES is wrong, and the first five of
# those are what real runs really wrote. (The "fi" of "final" in the sources is
# the single ligature character a PDF stores, and the dashes, minus signs and
# Greek letters are the characters it stores, not look-alikes typed for the test.)
LAYOUT_SOURCES = {
    # A stacked fraction reaches the stored text as numerator, line break,
    # denominator, with no bar.
    "whittle": (
        "the susceptible–infectious–recovered (SIR) model when the population size is large and a small\n"
        "number of infectious individuals are introduced. In Whittle’s approximation, ifI(0) = i infectious\n"
        "individuals are introduced into the population, then the probability of a major outbreak is\n"
        "1 −\n( 1\nR0\n)i\n(1)\n"
        "or, alternately, the probability of disease extinction is(1/R0)i [32]. Important assumptions in this\n"
        "approximation are that each infected individual g"
    ),
    # A PDF's text with a space put inside words, and a formula it set on
    # lines of its own.
    "britton": (
        "result s from probabilistic analyses of\n"
        "a class of epidemic models (containing the general stochast ic epidemic model) it is known\n"
        "that in case a major outbreak occurs in a large community, the n the outbreak size Z is\n"
        "approximately normally distributed with mean nτ and variance nσ 2 where τ and σ 2 are\n"
        "functions of the model parameters. These results, together with delta-method, can be\n"
        "used to obtain an explicit estimate ˆR0 and standard error for the estimate (see Section\n"
        "5.4 in Diekmann et al. (2013)):\n"
        "ˆR0 = − log(1 − Z/n )\n"
        "Z/n s.e. ( ˆR0) = 1√ n\n√\n1 +c2\nv(1 − Z/n ) ˆR2\n0\n(Z/n )(1 − Z/n ) .\n"
        "The point estimate is based on the so-called ﬁnal size equati on for the limiting fraction\n"
        "infectedτ: 1− τ =e− R0τ . The expression for the standard error contains one unknown p"
    ),
    # A hyphen with a space before it at the end of a line, and spaces inside
    # brackets.
    "practical_guide": (
        "ions, identical dynamics occur each time the system is \nsolved numerically. "
        "However, this deterministic formulation is inap -\n"
        "propriate for modelling the start of an outbreak, when randomness in \n"
        "contacts between individuals is important for determining whether or \n"
        "not a major outbreak occurs. Stochastic models account for this \n"
        "randomness and can be simulated using various methods, including \n"
        "variants of the Gillespie stochastic simulation algorithm ( Gillespie, \n"
        "1977 ). \nUnder the Gillespie direct method, each event (for the SIR model, \n"
        "infection events and removal events) is simulated. For the SIR model at \n"
        "time t , the probability "
    ),
    "percolation_discussion": (
        "n [1]. In this paper, we showed that epid emic\n"
        "percolation networks can be used to analyze stochastic SIR models with random\n"
        "and proportionate mixing. In the limit of a large population, the epidem ic\n"
        "percolation network for these models is purely directed. Using the p robability\n"
        "generating function for its degree distribution, we accurately pre dicted the mean\n"
        "size of outbreaks and the probability and ﬁnal size of epidemics for a variety of\n"
        "models in homogeneous and heterogeneous populations.\n"
        "The ability of epidemic percolation networks to analyze both network -based\n"
        "and fully-mixed epidemic models makes them a simple but powerful gene raliza-\n"
        "tion of earlier meth"
    ),
    "percolation_abstract": (
        "cted co ntact net-\n"
        "works. We then show how the same theory can be used to analyze st ochastic\n"
        "SIR models with random and proportionate mixing. The epidemic perco lation\n"
        "networks for these models are purely directed because undirecte d edges disap-\n"
        "pear in the limit of a large population. In a series of simulations, we show\n"
        "that epidemic percolation networks accurately predict the mean ou tbreak size\n"
        "and probability and ﬁnal size of an epidemic for a variety of epidemic mo dels in\n"
        "homogeneous and heterogeneous populations. Finally, we show tha t epidemic\n"
        "percolation networks can be used to re-derive classical results fr om several dif-\n"
        "ferent areas of infectious disease epidemiology. In an ap"
    ),
    # A web page's full text with its mathematics taken out entirely: each
    # formula is simply gone, and nothing in what is left says what it was.
    "allen_primer": (
        "Summarized in Table 1 are the changes,  and , associated with the two events, infection and recovery.\n"
        "Given  and , the epidemic ends at time t, when . The states , where  are referred to as absorbing "
        "states; the epidemic stops when an absorbing state is reached. The absorbing states are the states  with .\n"
        "Kolmogorov differential"
    ),
    "kermack": (
        "The disease spreads from the affected to the unaffected by contact infection. Each infected person "
        "runs through the course of his sickness, and finally is removed from the number of those who are sick, "
        "by recovery or by death. The chances of recovery or death vary from day to day during the course of his "
        "illness. The chances that the affected may convey infection to the unaffected are likewise dependent "
        "upon the stage of the sickness. As the epidemic spreads, the number of unaffected members of the "
        "community becomes reduced."
    ),
    "kermack_termination": (
        "One of the most important probems in epidemiology is to ascertain whether this termination occurs only "
        "when no susceptible individuals are left, or whether the interplay of the various factors of "
        "infectivity, recovery and mortality, may result in termination, whilst many susceptible individuals "
        "are still present in the unaffected population."
    ),
    "andreasen": (
        "When mixing heterogeneities arise only from variation in contact rates and proportionate mixing, the "
        "final size of the epidemic in a heterogeneously mixing population is always smaller than that in a "
        "homogeneously mixing population with the same basic reproduction number . For other mixing patterns, "
        "the relation may be reversed."
    ),
    "mathmodels": (
        "The random effects among individuals tend to cancel each other out as the number of infected "
        "individuals increases — the law of large numbers. Therefore, even if the underlying distribution "
        "of the number of secondary cases is highly skew, an epidemic will progress smoothly as long as the "
        "expected incidence at each observation is reasonably large. If the incidence of infection is small, "
        "however, more complex and resurgent epi"
    ),
}
_WHITTLE_HEAD = (
    "In Whittle’s approximation, ifI(0) = i infectious individuals are introduced into the "
    "population, then the probability of a major outbreak is "
)
_ALLEN_PRIMER_QUOTE = (
    "Given S(t) and I(t), the epidemic ends at time t, when I(t)=0. The states (s,0), where "
    "s=0,1,...,N, are referred to as absorbing states."
)
_PRACTICAL_GUIDE_QUOTE = (
    "this deterministic formulation is inappropriate for modelling the start of an outbreak, when "
    "randomness in contacts between individuals is important for determining whether or not a major "
    "outbreak occurs."
)
# name -> (source, quotation): all of them are in their source.
LAYOUT_QUOTES = {
    "spaces inside words of the source": (
        "percolation_discussion",
        "Using the probability generating function for its degree distribution, we accurately predicted "
        "the mean size of outbreaks and the probability and final size of epidemics for a variety of "
        "models in homogeneous and heterogeneous populations.",
    ),
    "spaces inside words of the source, another copy": (
        "percolation_abstract",
        "we show that epidemic percolation networks accurately predict the mean outbreak size and "
        "probability and final size of an epidemic for a variety of epidemic models in homogeneous and "
        "heterogeneous populations.",
    ),
    "a space inside a word, then a formula": (
        "britton",
        "The point estimate is based on the so-called final size equation for the limiting fraction "
        "infectedτ: 1− τ =e− R0τ .",
    ),
    "a space inside a superscripted variable": (
        "britton",
        "the outbreak size Z is approximately normally distributed with mean nτ and variance nσ2",
    ),
    "the source's stray 'the n the' is 'then the'": (
        "britton",
        "in case a major outbreak occurs in a large community, then the outbreak size Z is "
        "approximately normally distributed with mean nτ and variance nσ2",
    ),
    "a hyphen with a space before it": ("practical_guide", _PRACTICAL_GUIDE_QUOTE),
    "that, and spaces inside brackets": (
        "practical_guide",
        "However, " + _PRACTICAL_GUIDE_QUOTE + " Stochastic models account for this randomness and can "
        "be simulated using various methods, including variants of the Gillespie stochastic simulation "
        "algorithm (Gillespie, 1977).",
    ),
    "a fraction with its bar": ("whittle", _WHITTLE_HEAD + "1 − ( 1 / R0 )i"),
    "a fraction, no spaces around the bar": ("whittle", _WHITTLE_HEAD + "1 − (1/R0)i"),
    "a fraction, caret exponent": ("whittle", _WHITTLE_HEAD + "1-(1/R0)^i"),
}
# name -> (source, quotation): every word of them is in the source, and they are
# still not found. The source has lost the formulas the quotation has between
# those words ("Given  and , the epidemic ends at time t, when ."), so nothing
# in it says what those formulas were. Matching the words on either side of a
# hole would accept any formula a quotation put there, so a quotation that spans
# one is treated as not in the source: the decision is to stay strict.
LOST_FORMULA_QUOTES = {
    "formulas the source has lost": ("allen_primer", _ALLEN_PRIMER_QUOTE),
    "the same, written in LaTeX": (
        "allen_primer",
        "Given $S(t)$ and $I(t)$, the epidemic ends at time t, when $I(t)=0$. The states $(s,0)$, where "
        "$s=0,1,\\ldots,N$, are referred to as absorbing states.",
    ),
    "the same, with a different formula": (
        "allen_primer", _ALLEN_PRIMER_QUOTE.replace("I(t)=0", "I(t)=7"),
    ),
    "only the words either side of one hole": (
        "allen_primer",
        "the epidemic ends at time t, when I(t)=0. The states (s,0), where s=0,1,...,N, are referred "
        "to as absorbing states",
    ),
}
# name -> (source, quotation): none of them is in their source.
LAYOUT_MISQUOTES = {
    # What real runs wrote, and the source shows they got wrong.
    "a word left out": (
        "kermack_termination",
        "One of the most important probems in epidemiology is to ascertain whether this termination occurs "
        "only when no susceptible individuals are left, or whether the interplay of the various factors of "
        "infectivity, recovery and mortality, may result in termination, whilst many susceptible "
        "individuals still present in the unaffected population.",
    ),
    "a word changed": (
        "andreasen",
        "When mixing heterogeneities arise only from variation in contact rates and proportionate mixing, "
        "the final size of an epidemic in a heterogeneously mixing population is always smaller than that in "
        "a homogeneously mixing population with the same basic reproduction number .",
    ),
    "a word in another script": (
        "mathmodels",
        "The random effects among individuals tend to cancel each other out as the number of infected "
        "individuals increases — the law of large numbers. ამიტომ, "
        "even if the underlying distribution of the number of secondary cases is highly skew, an epidemic "
        "will progress smoothly as long as the expected incidence at each observation is reasonably large.",
    ),
    "two sentences that are not neighbours": (
        "kermack",
        "The disease spreads from the affected to the unaffected by contact infection. Each infected person "
        "runs through the course of his sickness, and finally is removed from the number of those who are "
        "sick, by recovery or by death. As the epidemic spreads, the number of unaffected members of the "
        "community becomes reduced.",
    ),
    "a word the source garbles, left out": (
        "britton",
        "in case a major outbreak occurs in a large community, the outbreak size Z is approximately "
        "normally distributed with mean nτ and variance nσ2",
    ),
    # The quotations above, with one thing changed.
    "a word changed in a source with spaces in its words": (
        "percolation_discussion",
        "Using the possibility generating function for its degree distribution, we accurately predicted "
        "the mean size of outbreaks and the probability and final size of epidemics for a variety of "
        "models in homogeneous and heterogeneous populations.",
    ),
    "a word changed after a hyphen break": (
        "practical_guide",
        _PRACTICAL_GUIDE_QUOTE.replace("randomness", "uncertainty"),
    ),
    "a word left out after a hyphen break": (
        "practical_guide",
        _PRACTICAL_GUIDE_QUOTE.replace("start of an outbreak", "start of outbreak"),
    ),
    "a word changed before a formula": (
        "britton",
        "The point estimate is based on the so-called initial size equation for the limiting fraction "
        "infectedτ: 1− τ =e− R0τ .",
    ),
    "a formula the source has, changed": (
        "britton",
        "The point estimate is based on the so-called final size equation for the limiting fraction "
        "infectedτ: 1− τ =e− R1τ .",
    ),
    # One word where the source has two, and two where it has one: the space
    # the source has is not one the quotation may add.
    "a space the source does not have": (
        "practical_guide",
        _PRACTICAL_GUIDE_QUOTE.replace("formulation", "form ulation"),
    ),
    "two words for the one the source hyphenates": (
        "practical_guide",
        _PRACTICAL_GUIDE_QUOTE.replace("inappropriate", "in appropriate"),
    ),
    "two words for one, in a source with spaces in its words": (
        "percolation_abstract",
        "we show that epidemic percolation networks accurately predict the mean out break size and "
        "probability and final size of an epidemic",
    ),
    # The fraction, with what it says changed.
    "a fraction inverted": ("whittle", _WHITTLE_HEAD + "1 − ( R0 / 1 )i"),
    "another denominator": ("whittle", _WHITTLE_HEAD + "1 − ( 1 / R1 )i"),
    "another exponent": ("whittle", _WHITTLE_HEAD + "1 − ( 1 / R0 )2"),
    "a plus for the minus": ("whittle", _WHITTLE_HEAD + "1 + ( 1 / R0 )i"),
    "a product for the fraction": ("whittle", _WHITTLE_HEAD + "1 − ( 1 * R0 )i"),
    "a bar that is between no two operands": ("whittle", _WHITTLE_HEAD + "1 / − ( 1 R0 )i"),
    "a fraction of another sentence": (
        "whittle",
        _WHITTLE_HEAD.replace("major outbreak", "minor outbreak") + "1 − ( 1 / R0 )i",
    ),
    # A formula put into words the source has intact.
    "a formula between words the source has next to each other": (
        "kermack",
        "The disease spreads from the affected to the unaffected by contact infection. Each infected "
        "person runs through the course of x=1 his sickness, and finally is removed from the number of "
        "those who are sick",
    ),
}


def test_a_quotation_a_source_has_only_in_another_layout_is_not_found() -> None:
    """Each quotation is the source's own words, which the source's stored text has with spaces inside words, a hyphen
    broken with a space before it, or a fraction with no bar. None is found: the allowances that found them also found
    quotations that say something else (planted on stored quotes: 19 of 19 words run together, 2 of 5 fraction bars),
    and of 1362 stored quotes found, 2 needed one."""
    from core.engine import _quote_in_source

    for name, (source, quote) in LAYOUT_QUOTES.items():
        assert not _quote_in_source(quote, LAYOUT_SOURCES[source]), name


def test_words_run_together_a_power_or_a_fraction_changed_are_not_found() -> None:
    """The misquotations an allowance for layout let through, each at least 25 characters long."""
    from core.engine import _quote_in_source

    source = ("there is an increase in sensitivity to detect effects. Corrections are a useful tool for this. "
              "The sample was 10^3 units. The risk is 1 2 for each case.")
    assert _quote_in_source("an increase in sensitivity to detect effects", source)
    assert not _quote_in_source("an increase insensitivity to detect effects", source)
    assert not _quote_in_source("Corrections area useful tool for this", source)
    assert not _quote_in_source("The sample was 103 units.", source)
    assert not _quote_in_source("The risk is 1/2 for each case", source)


def test_a_quotation_of_other_words_is_not_in_a_source_however_it_is_laid_out() -> None:
    """The same sources, with a word changed, left out or added, two sentences
    run together, a fraction or a formula changed, a space the source does not
    have. If this ever goes green the check no longer protects a paper from a
    misquotation: every layout allowance above is only for spacing."""
    from core.engine import _quote_in_source

    for name, (source, quote) in LAYOUT_MISQUOTES.items():
        assert not _quote_in_source(quote, LAYOUT_SOURCES[source]), name


def test_a_quotation_is_not_in_another_source() -> None:
    from core.engine import _quote_in_source

    for name, (source, quote) in LAYOUT_QUOTES.items():
        for other, text in LAYOUT_SOURCES.items():
            if other != source:
                assert not _quote_in_source(quote, text), (name, other)


def test_every_word_of_a_quotation_must_be_in_the_source_however_it_is_spaced() -> None:
    """Each accepted quotation, with each of its words in turn changed to
    another word of the same source, to a word no source has, or left out."""
    from core.engine import _quote_in_source

    for name, (source, quote) in LAYOUT_QUOTES.items():
        words = quote.split(" ")
        elsewhere = sorted({w for w in LAYOUT_SOURCES[source].split() if w.isalpha() and len(w) > 4})
        for k, word in enumerate(words):
            if not word.isalpha() or len(word) < 5 or k in (0, len(words) - 1):
                continue
            other = next(w for w in elsewhere if w.lower() != word.lower())
            for variant in (other, "zzqxvw", ""):
                changed = " ".join(words[:k] + ([variant] if variant else []) + words[k + 1:])
                assert not _quote_in_source(changed, LAYOUT_SOURCES[source]), (name, word, variant)


def test_a_quotation_that_spans_a_formula_the_source_has_lost_is_not_found() -> None:
    """The stored text of a web page can have its formulas removed altogether:
    the Allen primer's "Given S(t) and I(t), the epidemic ends at time t, when
    I(t)=0." is stored as "Given  and , the epidemic ends at time t, when ."
    Every word of the quotation is there, in order, and it is still not found:
    nothing in the source says what the formula between two words was, so
    accepting the words would accept any formula a quotation put there. The
    decision is to stay strict; a quotation that spans such a hole is
    unsupported, and the writer has to quote words the source has whole."""
    from core.engine import _quote_in_source

    source = LAYOUT_SOURCES["allen_primer"]
    # The source really is what the docstring says, and the words really are all there.
    assert "Given  and , the epidemic ends at time t, when ." in source
    for name, (which, quote) in LOST_FORMULA_QUOTES.items():
        assert not _quote_in_source(quote, LAYOUT_SOURCES[which]), name
    # Words the source has whole, right after a hole, are found as before.
    assert _quote_in_source("the epidemic stops when an absorbing state is reached", source)
    # A source that still has its formulas is compared with them, so a number
    # that changed there is caught (ALLEN_FABRICATIONS above).
    assert not _quote_in_source(
        "if R0 > 2" + _ALLEN_TAIL + "1-(1/R0)^i", _allen_text()
    )


def test_a_source_with_windows_line_breaks_is_read_the_same() -> None:
    from core.engine import _quote_in_source

    # The quote spans a line break of the source.
    source = "The outbreak ends\nwhen the last infectious case recovers, and not before."
    quote = "The outbreak ends when the last infectious case recovers"
    assert _quote_in_source(quote, source)
    assert _quote_in_source(quote, source.replace("\n", "\r\n"))
    assert not _quote_in_source("The outbreak ends when the first infectious case recovers",
                                source.replace("\n", "\r\n"))


def test_a_quotation_that_folds_to_nothing_is_not_in_every_source() -> None:
    from core.engine import _quote_in_source

    assert not _quote_in_source("$" * 40, LAYOUT_SOURCES["kermack"])
    assert not _quote_in_source("^_" * 20, LAYOUT_SOURCES["kermack"])


def test_the_grounding_accepts_a_quotation_as_written_and_nothing_laid_out_otherwise(
    tmp_path: Path,
) -> None:
    """End to end through the node, on the stored sources: a quotation the source has only in another layout, a
    misquotation, a quotation across a formula the source lost and two sentences run together are unsupported; words
    the source has as written are a citation."""
    eng = _engine(tmp_path)
    order = ["whittle", "britton", "allen_primer", "practical_guide", "kermack"]
    # (source number, quotation) in the order the sources are cited.
    cited = [
        (1, LAYOUT_QUOTES["a fraction with its bar"][1]),
        (2, LAYOUT_MISQUOTES["a formula the source has, changed"][1]),
        (3, LOST_FORMULA_QUOTES["formulas the source has lost"][1]),
        (4, LAYOUT_QUOTES["a hyphen with a space before it"][1]),
        (5, LAYOUT_MISQUOTES["two sentences that are not neighbours"][1]),
        (3, "the epidemic stops when an absorbing state is reached"),
    ]
    _set_chat(eng, json.dumps({"claims": [
        {"claim": f"claim {k} [{n}]", "basis": "citation", "citation_index": n, "quote": quote}
        for k, (n, quote) in enumerate(cited, start=1)
    ], "summary": ""}))
    state = {
        "topic": "t",
        "paper_md": _paper(tmp_path, "# P\n\nSee [1], [2], [3], [4], [5].\n"),
        "literature": [
            {"content": LAYOUT_SOURCES[name],
             "metadata": {"title": f"Source {name}", "doi": f"10.1/{name}", "source": "openalex"}}
            for name in order
        ],
    }
    claims = asyncio.run(eng._node_claim_check(state))["claim_grounding"]["claims"]  # type: ignore[arg-type]
    assert [c["basis"] for c in claims] == [
        "unsupported", "unsupported", "unsupported", "unsupported", "unsupported", "citation",
    ]
    assert "the quote is not in the text of [1]" in claims[0]["evidence"]
    assert "the quote is not in the text of [2]" in claims[1]["evidence"]
    # The source has lost the formulas the quotation has: not found, by decision.
    assert "the quote is not in the text of [3]" in claims[2]["evidence"]
    assert "the quote is not in the text of [5]" in claims[4]["evidence"]


def test_the_check_sees_the_text_of_each_source_the_paper_cites(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    seen: list[str] = []

    async def fake_chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        seen.append(prompt)
        return json.dumps({"claims": [], "summary": ""})

    eng._chat = fake_chat  # type: ignore[assignment,method-assign]
    paper = "# P\n\nEuler is unstable in oscillatory systems [1]. See also [W1].\n\n## References\n\n2. Vlasov [2]\n"
    state = {"topic": "t", "paper_md": _paper(tmp_path, paper), "literature": _literature()}
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    prompt = seen[0]
    assert "[1] Geometric integration using discrete gradients · DOI:10.1098/rsta.1999.0363\nText:" in prompt
    assert "many dissipative systems" in prompt and "explicit Euler adds energy" in prompt
    # Cited only in the paper's own reference list: title only.
    assert "[2] Vlasov simulation · DOI:10.1/v" in prompt and "plasma echoes" not in prompt


def test_citing_sentences_spell_out_lists_and_ranges() -> None:
    from core.engine import _citing_sentences

    paper = (
        "# T\n\nFirst claim [1, 3]. Second claim [2–4] and a page [W2].\n"
        "Third [5-5].\n\n## References\n\n1. Something [9].\n"
    )
    found = _citing_sentences(paper)
    assert sorted(found) == ["1", "2", "3", "4", "5", "W2"]
    assert found["3"] == ["First claim [1, 3].", "Second claim [2–4] and a page [W2]."]
    assert "9" not in found


def test_claim_check_no_paper_skips(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    out = asyncio.run(eng._node_claim_check({"topic": "t"}))  # type: ignore[arg-type]
    assert out == {}


def test_claim_check_unparseable_llm_is_safe(tmp_path: Path) -> None:
    """A reply that isn't the expected {claims: [...]} shape must not abort the
    quest (the ledger stays a safe, empty 0/0) -- but it also must not look
    like a genuine "0 unsupported claims" clean bill: status is "unknown" and
    claim_check_failed names why, so the review still marks citations
    unchecked instead of treating this draft as fully grounded."""
    eng = _engine(tmp_path)
    _set_chat(eng, "not json at all")
    state = {"topic": "t", "paper_md": _paper(tmp_path), "literature": []}
    out = asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    g = out["claim_grounding"]
    assert g["total"] == 0 and g["unsupported"] == []
    assert g["status"] == "unknown"
    assert out["claim_check_failed"]


def test_claim_check_zero_claims_on_a_substantial_paper_is_suspicious(tmp_path: Path) -> None:
    """A well-formed {claims: []} reply is normally a clean, real zero -- but
    not when the checked paper has a substantial body: that combination is
    much more likely the model failing to extract anything than a paper that
    genuinely makes no substantive claims."""
    eng = _engine(tmp_path)
    _set_chat(eng, json.dumps({"claims": [], "summary": "nothing to check"}))
    long_body = "# T\n\n" + ("This is a real sentence with content. " * 200)
    state = {"topic": "t", "paper_md": _paper(tmp_path, long_body), "literature": []}
    out = asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    g = out["claim_grounding"]
    assert g["total"] == 0
    assert g["status"] == "unknown"
    assert out["claim_check_failed"]


def test_claim_check_genuinely_empty_short_paper_is_clean(tmp_path: Path) -> None:
    """The same well-formed {claims: []} reply on a short paper is a real,
    clean zero -- not everything with 0 claims is suspicious."""
    eng = _engine(tmp_path)
    _set_chat(eng, json.dumps({"claims": [], "summary": "nothing to check"}))
    state = {"topic": "t", "paper_md": _paper(tmp_path), "literature": []}
    out = asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    g = out["claim_grounding"]
    assert g["total"] == 0
    assert g["status"] == "ok"
    assert out["claim_check_failed"] == ""


def test_claim_check_provider_failure_is_non_fatal(tmp_path: Path) -> None:
    """A transient provider outage during the grounding call (e.g. a Copilot
    bridge stall) must NOT abort the quest. claim_check runs after the paper is
    already written; it degrades to "grounding not run" (empty result, no
    ledger) so review + output generation still proceed on resume-free."""
    eng = _engine(tmp_path)

    async def boom_chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        raise RuntimeError(
            "Copilot backend was unavailable across 6 retry attempts "
            "(bridge stalled: no part for 180 s)"
        )
    eng._chat = boom_chat  # type: ignore[assignment,method-assign]

    state = {"topic": "t", "paper_md": _paper(tmp_path), "literature": []}
    # Does not raise — the node records the provider failure instead.
    out = asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    assert out["claim_grounding"] == {}
    assert "Copilot backend was unavailable" in out["claim_check_failed"]
    # The reviewer is told the check failed, not that it was never meant to run.
    assert "FAILED" in _format_claim_grounding(out)
    # No ledger is written when grounding never produced a result.
    assert not (tmp_path / "paper" / "claims.json").exists()


# --- how much of each cited source the check sees -----------------------------

# A quest's text of Brauer 2017, "Mathematical epidemiology: Past, present, and
# future", as FI stored it (inline formulas already blank), trimmed to its
# opening and its "Stochastic models" section. The paper below is that quest's
# six sentences citing it, renumbered [1]. Its claim check saw 1,500 characters
# of the source: the abstract and the Galton-Watson paragraph. It rejected the
# "critical mass" sentence as "truncated", though the source says so further on.
BRAUER_2017 = {
    "title": "Mathematical epidemiology: Past, present, and future",
    "doi": "10.1016/j.idm.2017.02.001",
    "source": "openalex",
}
BRAUER_PAPER = (
    "# Stochastic and deterministic SIR\n\n## Introduction\n\n"
    "However, deterministic models assume a continuous population and homogeneous mixing, which are often "
    "inaccurate descriptions of the early stages of an outbreak when the number of infected individuals is "
    "very small [1]. In these regimes, transmission is a stochastic event.\n\n"
    "For $R_0 > 1$, branching process theory suggests that the probability of a minor outbreak (extinction) "
    "is $1/R_0$, meaning the probability of a major outbreak is $1 - 1/R_0$ [1]. Once an outbreak escapes "
    "this initial stochastic phase and reaches a critical mass, its trajectory is expected to converge toward "
    "the deterministic prediction [1].\n\n## Discussion\n\n"
    "The convergence of the outbreak probability to $1 - 1/R_0$ for $R_0 > 1$ aligns with the theory of "
    "Galton-Watson branching processes [1]. In these models, the probability of extinction for a single "
    "infective is the smallest root of the generating function, which for the simple SIR model simplifies to "
    "$1/R_0$ [1].\n\n"
    "However, our results show that the deterministic prediction does not represent the *average* outcome of "
    "all stochastic realizations, but rather the *conditional* outcome given that the disease avoids early "
    "extinction [1].\n"
)
# Where the source supports the "critical mass" sentence.
BRAUER_SUPPORT = "make a transition to a compartmental model when the epidemic has become established"


def _brauer_text() -> str:
    return (Path(__file__).parent / "fixtures" / "claim_check_brauer_2017.txt").read_text(encoding="utf-8")


def test_the_source_excerpt_is_as_long_as_the_budget_allows(monkeypatch) -> None:
    from core import engine as E

    text = _brauer_text()
    sentences = E._citing_sentences(BRAUER_PAPER)["1"]
    lengths = {}
    for budget in (1500, 6000):
        monkeypatch.setattr(E, "_CLAIM_SOURCE_CHARS", budget)
        excerpt = E._claim_source_block("1", BRAUER_2017, text, sentences).split("\nText:\n", 1)[1]
        assert len(excerpt) <= budget
        lengths[budget] = len(excerpt)
    assert lengths[1500] < lengths[6000]


def test_cited_numbers_are_the_sentences_own() -> None:
    from core.engine_base import cited_numbers

    sentences = [
        "The bound at level 0.05 is 4.8317 [2], and <!-- fi:v {{v:ratio @ q=0.01}} -->4.910<!-- /fi:v --> here.",
        "Over 3 settings and 200 trials the bound held (4.8317 again) [2].",
    ]
    # In order, once each; FI's value marks and single digits are left out; the number a mark holds is kept.
    assert cited_numbers(sentences) == ["0.05", "4.8317", "4.910", "200"]


def test_a_cited_table_value_reaches_the_claim_check() -> None:
    from core import engine as E

    # Prose paragraphs that each nearly fill a passage and share the sentence's words; the table shares none of them.
    prose = "\n\n".join(("The damping ratio of the coupled oscillator at its usual operating point is bounded by the damping "
                         "constant of the spring. " * 12)[:1180] for _ in range(8))
    # Too long to be taken only to fill the room the prose leaves.
    table = ("q\n" + "\n".join(f"0.{i:02d}" for i in range(1, 31)) + "\nratio\n4.9102\n4.8317\n"
             + "\n".join(f"1.{9000 - 17 * i}" for i in range(28)) + "\nTable 2: computed values.")
    text = "Title: A made-up source\n\n" + prose + "\n\n" + table + "\n\n" + prose
    sentences = ["The damping ratio at the usual operating point is 4.8317 [2]."]
    block = E._claim_source_block("2", {"title": "A made-up source"}, text, sentences)
    assert "4.8317" in block.split("\nText:\n", 1)[1]
    # The same sentence with a value the source does not have brings no table in.
    planted = E._claim_source_block("2", {"title": "A made-up source"}, text, [sentences[0].replace("4.8317", "4.8417")])
    assert "4.8317" not in planted


def test_the_check_sees_the_passage_that_supports_a_citation(tmp_path: Path) -> None:
    from core.engine import _normalized_text

    text = _brauer_text()
    # The passage is past the first 1,500 characters, and the excerpt of the
    # sentences' most related passages did not reach it at that size.
    assert _normalized_text(text).find(BRAUER_SUPPORT) > 1500
    eng = _engine(tmp_path)
    seen: list[str] = []

    async def fake_chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        seen.append(prompt)
        return json.dumps({"claims": [], "summary": ""})

    eng._chat = fake_chat  # type: ignore[assignment,method-assign]
    state = {"topic": "t", "paper_md": _paper(tmp_path, BRAUER_PAPER),
             "literature": [{"content": text, "metadata": BRAUER_2017}]}
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    prompt = _normalized_text(seen[0])
    assert BRAUER_SUPPORT in prompt
    assert "we define the generating function" in prompt
    assert "distinction between a minor outbreak and a major epidemic" in prompt


# --- how much of the quest's OWN evidence the check sees ----------------------

# A real SIR run's shape. Its analysis produced 14 key findings, the last of
# them an exact finite-state validation, and results that open with an
# 80,000-character parameter sweep. The findings, the supported claims and the
# results were serialised together and cut at 4,000 characters, which showed
# 3.5% of the 113,460 the run had: the cut fell inside the 12th finding and the
# 14th never appeared. The check called that validation unsupported, the
# rewrite deleted the table that proved it, and the next review asked for the
# table back.
VALIDATION_FINDING = (
    "[validation:N=100] Exact CTMC threshold probabilities were 0.229, 0.131, and 0.0617 "
    "for R0=0.9; 0.422, 0.357, and 0.313 for R0=1.5; and 0.672, 0.660, and 0.658 for R0=3 "
    "across the three thresholds. Each fell within the corresponding Gillespie Wilson "
    "interval; exact and Gillespie mean final-size fractions were also close."
)


def _sweep_findings(n: int = 16) -> list[str]:
    """Findings shaped like the run's per-stratum ones, long enough together
    that the old 4,000-character cut could not reach what follows them."""
    return [
        f"[by_R0:{i}] With branching reference 1/3, probabilities at N=100 for tau=0.05, "
        f"0.10, and 0.20 were 0.427 (Wilson 95% CI 0.372-0.483), 0.360, and 0.313; the "
        f"paired bootstrap comparison across thresholds stayed consistent with finite-N "
        f"sampling in stratum {i}."
        for i in range(n)
    ]


def _evidence_block(prompt: str) -> str:
    """The evidence section of a claim-check prompt."""
    return prompt.split("## This quest's own evidence", 1)[1].split("## The paper's sources", 1)[0]


def _capture(eng: Engine) -> list[str]:
    seen: list[str] = []

    async def fake_chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        seen.append(prompt)
        return json.dumps({"claims": [], "summary": ""})

    eng._chat = fake_chat  # type: ignore[assignment,method-assign]
    return seen


def test_the_analysis_prose_is_not_evidence_for_the_paper(tmp_path: Path) -> None:
    """A real paper said "OLS SD 1,920" where the run's value was 1849.0. The analysis step's own prose carried the same
    wrong number, and as evidence it made the paper's number check itself. Only the run's results are evidence."""
    eng = _engine(tmp_path)
    seen = _capture(eng)
    state = {"topic": "t", "paper_md": _paper(tmp_path, "# Paper\n\nThe OLS SD was 1,920 J/mol.\n"),
             "analysis": {"key_findings": ["The OLS SD was 1,920 J/mol."],
                          "claims_supported": [{"claim": "OLS SD is 1,920", "evidence": "1920 J/mol"}]},
             "result_json": {"ols": {"sd": 1849.0}}, "literature": []}
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    block = _evidence_block(seen[0])
    assert "1849" in block
    assert "1,920" not in block and "1920" not in block


def test_the_results_branch_the_findings_name_reaches_the_check(tmp_path: Path) -> None:
    """The results open with a sweep far larger than any budget, so every
    leading slice of them is that sweep. The branch the findings actually talk
    about has to be chosen, not waited for."""
    sweep = {str(i): {"conditional_major_final_size_fraction":
                      {"mean": 0.5 + i / 1000, "iqr": [0.1, 0.2], "n": 300}}
             for i in range(200)}
    validation = {"N": 100, "by_R0": {"0.9": {
        "exact_outbreak_probability": 0.22879608811337607,
        "exact_mean_final_size_fraction": 0.0468407125395854,
        "exact_final_size_pmf": [i / 1000 for i in range(101)],
    }}}
    eng = _engine(tmp_path)
    seen = _capture(eng)
    state = {"topic": "t", "paper_md": _paper(tmp_path),
             "analysis": {"key_findings": [VALIDATION_FINDING]},
             "result_json": {"by_R0": sweep, "validation": validation},
             "literature": []}
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    block = _evidence_block(seen[0])
    assert "exact_outbreak_probability" in block
    assert "0.2287960881" in block
    # The sweep did not fit whole: it is split and fills only the room the branch the findings name leaves.
    assert "shown in part:" in block
    # And the array behind the validation is named and bounded, not printed.
    assert "exact_final_size_pmf" in block
    assert "[101 values, 0 to 0.1]" in block


def test_a_long_numeric_array_is_summarised_not_printed() -> None:
    from core.engine import _summarise_long_arrays

    out = _summarise_long_arrays({
        "pmf": [i / 100 for i in range(101)],
        "wilson95": [0.372, 0.483],
        "labels": ["a"] * 40,
        "nested": {"deep": list(range(50))},
    })
    assert out["pmf"] == "[101 values, 0 to 1]"
    assert out["nested"]["deep"] == "[50 values, 0 to 49]"
    # A short array, and one that isn't all numbers, are left alone.
    assert out["wilson95"] == [0.372, 0.483]
    assert out["labels"] == ["a"] * 40


def test_the_results_are_shown_whole_when_they_fit() -> None:
    from core.engine import _claim_results_block

    block = _claim_results_block({"a": 1, "b": 2}, query="a b", budget=14000)
    assert '"a": 1' in block and '"b": 2' in block
    # Nothing to say about branches when every one of them is there.
    assert "did not fit" not in block


def test_the_evidence_block_stays_within_its_budget() -> None:
    from core.engine import _claim_results_block

    budget = 6000
    results = _claim_results_block(
        {str(i): {"x": list(range(20))} for i in range(400)},
        query="x", budget=budget,
    )
    # A sweep of hundreds of branches: none of them fits whole, and naming
    # every one of them in the heading would itself overrun the budget.
    assert len(results) <= budget


def test_the_check_sees_how_the_study_was_run_and_the_results_the_paper_quotes(tmp_path: Path) -> None:
    """A real run had true method sentences (the generator, the solver, 10,000 oracle trials) and per-setting values
    called unsupported: the check was given neither the scripts nor the branch of the results the paper quoted."""
    from core import frozen_protocol

    eng = _engine(tmp_path)
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "experiment.py").write_text(
        "rng = np.random.Generator(np.random.PCG64(seed))\nORACLE_TRIALS = 10_000\n", encoding="utf-8")
    frozen_protocol.freeze(tmp_path, {"grid": {"R0": [1.5, 3.0]}, "runs_per_setting": 300},
                           approved_by="test", source="test")
    # The engine judged the oracle and it passed, while the script's own results (read from the wrong folder) say not.
    (tmp_path / "needs").mkdir(exist_ok=True)
    (tmp_path / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "ok", "attempts": [{"judged": [
        {"name": "two_person_exact", "value": 0.6, "expected": 0.6, "limit": 0.01, "passed_by_engine": True}]}]}),
        encoding="utf-8")
    seen: list[str] = []

    async def fake_chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        seen.append(prompt)
        return '{"claims": [], "summary": ""}'
    eng._chat = fake_chat  # type: ignore[assignment,method-assign]
    # A results tree too big for the budget: the paper quotes the per-setting branch, the findings do not mention it.
    results = {f"outbreak_growth_{i}": {"values": [0.001 * i + k for k in range(9)], "note": "outbreak growth " * 30}
               for i in range(60)}
    results["tbl"] = {f"cell_{k}": {"p": round(0.6931 + k * 1e-4, 4), "desc": "setting value " * 20} for k in range(20)}
    state = {
        "topic": "t", "paper_md": _paper(tmp_path, "# Paper\n\nIn cell_7 the tbl value p was 0.6938.\n"),
        "analysis": {"key_findings": ["outbreak growth"]}, "result_json": results,
        "figures": ["p.png"], "figure_records": {"p.png": {"file": "p.png", "axes": [
            {"title": "T", "ylabel": "y", "yscale": "linear", "ylim": [0, 1],
             "series": [{"label": "R0 = 1.5", "min": 0.2, "max": 0.2, "shows": "flat"}]}]}},
    }
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    (prompt,) = seen
    assert "PCG64" in prompt and "ORACLE_TRIALS = 10_000" in prompt
    assert '"runs_per_setting": 300' in prompt
    assert "figures/p.png" in prompt and "FLAT" in prompt
    assert "- two_person_exact: measured 0.6, expected 0.6 within 0.01: passed" in prompt
    assert "These verdicts are the ones that count" in prompt
    assert "0.6938" in prompt.split("## How the study was run")[0]  # in the results, not only in the paper


def test_a_rewrite_is_told_which_citations_the_check_confirmed() -> None:
    """A rewrite for the page limit dropped a citation the check had confirmed (Whittle 1955) and cited title-only books."""
    from core.engine import _format_review_for_writer

    state = {
        "review": {"verdict": "revise", "must_flag_hits": ["over_page_limit: cut about 200 words"]},
        "claim_grounding": {"claims": [
            {"claim": "Below threshold no major outbreak occurs.", "basis": "citation", "citation_index": 4},
            {"claim": "p_major was 0.36 at R0 = 1.5.", "basis": "experiment", "citation_index": None},
            {"claim": "An uncited aside.", "basis": "unsupported", "citation_index": None},
        ], "unsupported": ["An uncited aside."]},
    }
    text = _format_review_for_writer(state)  # type: ignore[arg-type]
    assert "Citations the check confirmed" in text and "[4] for: Below threshold no major outbreak occurs." in text
    assert "p_major was 0.36" not in text
    assert "Citations the check confirmed" not in _format_review_for_writer({"claim_grounding": state["claim_grounding"]})  # type: ignore[arg-type]


def test_a_value_a_model_read_off_a_figure_is_not_a_quote_of_the_source(tmp_path: Path) -> None:
    """The 2026-09-26 re-audit's P0-2: a figure reading was appended to the source's text and a quote of it passed the
    quote check, so a model's (possibly invented) value counted as the source's words."""
    from core.engine import _append_figure_readings

    invented = "The reported accuracy at the right edge is 99.9 percent."
    item = {"content": "The paper body contains no numerical accuracy statement at all, anywhere in its text.",
            "metadata": {"title": "A figure-heavy paper", "doi": "10.1/fig", "source": "openalex",
                         "figures": [{"number": 1, "page": 4, "reading": invented}]}}
    assert _append_figure_readings(item) == 1
    eng = _engine(tmp_path)
    seen: list[str] = []

    async def fake_chat(prompt: str, *, node: str = "") -> str:  # noqa: ARG001
        seen.append(prompt)
        return json.dumps({"claims": [{"claim": "Accuracy reaches 99.9 percent [1].", "basis": "citation",
                                       "citation_index": 1, "quote": invented, "evidence": "Fig. 1"}],
                           "summary": ""})
    eng._chat = fake_chat  # type: ignore[assignment,method-assign]
    state = {"topic": "t", "paper_md": _paper(tmp_path, "# P\n\nAccuracy reaches 99.9 percent [1].\n"),
             "literature": [item]}
    g = asyncio.run(eng._node_claim_check(state))["claim_grounding"]  # type: ignore[arg-type]
    (claim,) = g["claims"]
    assert claim["basis"] == "unsupported" and "unverified model observation" in claim["evidence"]
    # The check still sees the reading, labelled as a model's, apart from the source's text.
    assert "NOT the source's words" in seen[0] and invented in seen[0]


def test_a_reading_picked_for_relevance_keeps_its_label_and_a_readings_only_source_is_title_only() -> None:
    from core.engine import _FIGURE_READINGS_MARK, _format_lit_excerpt, _thin_source

    own = "The paper studies epidemics on networks. " * 60
    readings = "Read from the image: the attack rate is 99% at R0 = 3."
    content = own + "\n\n" + _FIGURE_READINGS_MARK + "\n\n" + readings
    excerpt = _format_lit_excerpt(content, "t", query="attack rate 99%", budget=600)
    assert "99%" in excerpt
    assert excerpt.index(_FIGURE_READINGS_MARK) < excerpt.index("99%"), "a reading never reaches a prompt unlabelled"
    only_readings = "\n\n" + _FIGURE_READINGS_MARK + "\n\n" + readings * 20
    assert _thin_source({"title": "t"}, only_readings) == "title"
    # Room the source's own text leaves goes to its readings.
    short = "Short abstract.\n\n" + _FIGURE_READINGS_MARK + "\n\n" + ("r" * 900)
    assert _format_lit_excerpt(short, "t", budget=1000).count("r") >= 800


# --- the method block the claim check is shown ----------------------------


def _code_tree(root: Path) -> None:
    code = root / "code"
    (code / "pkg").mkdir(parents=True)
    (code / "tests").mkdir()
    (code / "__pycache__").mkdir()
    (code / "simulate.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (code / "experiment.py").write_text("def main():\n    return 2\n", encoding="utf-8")
    (code / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (code / "pkg" / "model.py").write_text("def cd():\n    return log(dose)  # a heuristic\n", encoding="utf-8")
    (code / "pkg" / "plots.py").write_text("def draw():\n    pass\n", encoding="utf-8")
    (code / "tests" / "test_model.py").write_text("def test_x():\n    assert SECRET_TEST\n", encoding="utf-8")
    (code / "__pycache__" / "junk.py").write_text("JUNK = 1\n", encoding="utf-8")


def test_method_block_shows_package_code_in_order(tmp_path: Path) -> None:
    from core.engine import _claim_method_block

    _code_tree(tmp_path)
    block = _claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "code/pkg/model.py" in block and "return log(dose)" in block
    assert "SECRET_TEST" not in block and "JUNK" not in block
    # simulate.py, then experiment.py, then the model, the plotting file last
    order = [block.index(f"### code/{n}") for n in ("simulate.py", "experiment.py", "pkg/model.py", "pkg/plots.py")]
    assert order == sorted(order)
    assert "NOT SHOWN" not in block and "THE PLAN" not in block


def test_plotting_files_are_matched_by_whole_name_parts() -> None:
    from core.engine import _claim_code_order

    assert _claim_code_order("pkg/plots.py")[0] == 3 and _claim_code_order("figure_utils.py")[0] == 3
    assert _claim_code_order("make-charts.py")[0] == 3 and _claim_code_order("viz.py")[0] == 3
    # a core module whose name only contains such letters is a model module
    for core in ("draw_samples.py", "renderer.py", "reporting.py", "pkg/configure.py"):
        assert _claim_code_order(core)[0] == 1, core


def test_method_block_says_what_the_budget_cut_and_stops_there(tmp_path: Path, monkeypatch) -> None:
    from core import engine as _eng

    _code_tree(tmp_path)
    (tmp_path / "code" / "pkg" / "big.py").write_text("x = 1\n" * 4000, encoding="utf-8")
    monkeypatch.setattr(_eng, "_CLAIM_CODE_CHARS", 6000)
    block = _eng._claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "NOT SHOWN" in block and "code/pkg/big.py (cut)" in block
    assert "more characters of this file not shown" in block
    # once a file is cut nothing after it is included, even a small file that would fit
    assert "code/pkg/model.py (not shown)" in block and "return log(dose)" not in block
    assert "code/pkg/plots.py (not shown)" in block
    assert "### code/pkg/model.py" not in block and "### code/pkg/plots.py" not in block


def test_method_block_labels_protocol_as_the_plan(tmp_path: Path, monkeypatch) -> None:
    from core import engine as _eng

    monkeypatch.setattr(_eng._frozen, "protocol_of", lambda root: {"model": "Abbe imaging"})
    block = _eng._claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "THE PLAN (the frozen protocol: what was planned, NOT evidence of what ran)" in block
    assert "Abbe imaging" in block


def test_method_block_carries_fi_record_of_the_trials(tmp_path: Path) -> None:
    from core.engine import _claim_method_block

    assert "WHAT FI RAN" not in _claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [{"event": "trial", "cell": f"dose={d},resist={r}", "trial": t, "status": "ok"}
            for d in (20, 40) for r in ("CAR", "MOR") for t in range(5)]
    rows.append({"event": "trial", "cell": "dose=20,resist=CAR", "trial": 5, "status": "failed"})
    (raw / "ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    block = _claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "WHAT FI RAN (FI's own record" in block
    assert "4 setting(s), 21 trial(s) in all (20 finished, 1 failed); 5 to 6 trial(s) per setting" in block
    assert "- dose: 20, 40" in block and "- resist: CAR, MOR" in block
    assert "made smaller" not in block


def test_method_block_carries_the_engines_check_verdicts(tmp_path: Path) -> None:
    from core.engine import _claim_method_block

    (tmp_path / "needs").mkdir()
    (tmp_path / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "ok", "attempts": [{"judged": [
        {"name": "energy_conserved", "value": 1.0001, "expected": 1.0, "limit": 0.01, "passed_by_engine": True,
         "measured_by": "engine"}]}]}), encoding="utf-8")
    block = _claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "energy_conserved: measured 1.0001, expected 1 within 0.01: passed" in block


def test_a_check_the_reader_flagged_is_marked_not_shown(tmp_path: Path, monkeypatch) -> None:
    from core import engine as _eng

    (tmp_path / "needs").mkdir()
    (tmp_path / "needs" / "ORACLE_CHECK.json").write_text(json.dumps({"status": "ok", "attempts": [{"judged": [
        {"name": "energy_conserved", "value": 1.0, "expected": 1.0, "limit": 0.01, "passed_by_engine": True,
         "measured_by": "engine"}]}]}), encoding="utf-8")
    monkeypatch.setattr(_eng._code_review, "flagged_checks", lambda *a, **k: {"energy_conserved": "the check is a constant"})
    block = _eng._claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "do not say this check passed" in block and "passed_by_engine" not in block
    assert "energy_conserved: measured 1, expected 1 within 0.01: passed" not in block


def test_method_block_open_findings_header_only_when_there_are_some(tmp_path: Path) -> None:
    from core import code_review as _cr
    from core.engine import _claim_method_block

    _code_tree(tmp_path)
    plain = _claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "SECOND MODEL" not in plain and "No second model" not in plain
    # a reading that was never made: one neutral line, no reviewer instructions, no header
    _cr.save(tmp_path, {"skipped": "the same model wrote the code", "read_version": ""})
    skipped = _claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "No second model compared the code with the plan" in skipped
    assert "A SECOND MODEL'S READING" not in skipped and "Open points" not in skipped
    assert "do not ask for it to be changed" not in skipped
    # a real reading with something open: our header, the engine's list, no duplicated heading
    _cr.save(tmp_path, {"read_version": _cr.version(tmp_path / "code"), "version": _cr.version(tmp_path / "code"),
                        "not_reviewed": ["R1 the model computes the aerial image"]})
    read = _claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    assert "A SECOND MODEL'S READING OF THE CODE AGAINST THE PLAN (it can be wrong)" in read
    assert "R1 the model computes the aerial image" in read
    assert "## Open points" not in read and "do not ask for it to be changed" not in read


def test_claim_check_template_fills_every_placeholder() -> None:
    from string import Template

    text = (Path(__file__).resolve().parent.parent / "agents" / "claim_check.md").read_text(encoding="utf-8")
    out = Template(text).substitute(topic="T", evidence_block="E", method_block="M", references="R", paper="P")
    assert "WHAT FI RAN (FI's own record)" in out
    assert "where the code is shown, it does not ground a claim about how the study was run" in out
    assert "do not call a claim about that part `unsupported` just because it is not shown" in out
    assert "a constant in the code is never a result" in out
    assert "cannot ground a claim that it passed" in out


def test_a_sentence_found_unsupported_stays_so_while_the_paper_holds_it_unchanged(tmp_path: Path) -> None:
    """A later check that leaves an unsupported sentence out has not judged it: the sentence, still in the paper word for
    word, stays unsupported. A sentence the writer changed is judged afresh, and a check that judges it again decides."""
    planted = "In a supplementary sweep the effect reached 7.413 (95% CI 7.208 to 7.618)."
    eng = _engine(tmp_path)
    earlier = {"claims": [{"claim": planted, "basis": "unsupported", "citation_index": None, "quote": "",
                           "evidence": "no supplementary sweep was run"}]}
    _set_chat(eng, json.dumps({"claims": [], "summary": "no substantive claims found"}))
    state = {"topic": "t", "paper_md": _paper(tmp_path, f"# Paper\n\nWe find X.\n\n{planted}\n"),
             "claim_grounding": earlier}
    g = asyncio.run(eng._node_claim_check(state))["claim_grounding"]  # type: ignore[arg-type]
    assert g["unsupported"] == [planted], g
    # the writer changed the sentence: nothing is carried
    state["paper_md"] = _paper(tmp_path, "# Paper\n\nWe find X.\n\nNo supplementary sweep was run.\n")
    assert asyncio.run(eng._node_claim_check(state))["claim_grounding"]["unsupported"] == []  # type: ignore[arg-type]
    # the check judges the unchanged sentence again: its judgement stands
    state["paper_md"] = _paper(tmp_path, f"# Paper\n\nWe find X.\n\n{planted}\n")
    _set_chat(eng, json.dumps({"claims": [{"claim": planted, "basis": "experiment", "citation_index": None,
                                           "evidence": "the results hold it"}], "summary": ""}))
    assert asyncio.run(eng._node_claim_check(state))["claim_grounding"]["unsupported"] == []  # type: ignore[arg-type]


def _trial_record(root: Path) -> None:
    cells = [{"cell": {"n": n}, "key": f"n={n}", "metrics": {"score": {"values": vals}}}
             for n, vals in ((5, [1.10, 1.30, 1.20, 1.25]), (40, [2.71, 2.69, 2.70, 2.72]))]
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")


def test_a_setting_s_row_of_fi_s_tables_is_evidence_for_the_check(tmp_path: Path) -> None:
    """Delivered papers kept sentences about one setting's value as unsupported while FI's own tables of every setting,
    the ones the writer was given, showed the value: the check saw the run's summary only."""
    _trial_record(tmp_path)
    eng = _engine(tmp_path)
    seen = _capture(eng)
    state = {"topic": "t", "paper_md": _paper(tmp_path, "# Paper\n\nAt n = 40 the score is 2.705.\n"),
             "analysis": {}, "result_json": {"pooled": 1.9}, "literature": []}
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    block = _evidence_block(seen[0])
    assert "FI'S TABLES OF EVERY SETTING" in block and "n=40" in block and "2.705" in block


def test_the_check_reads_the_tables_the_writer_was_given(tmp_path: Path) -> None:
    from core import results_by_setting

    _trial_record(tmp_path)
    results_by_setting.keep_writer_note(tmp_path, "the tables as the writer saw them: n=5 row 1.21")
    assert results_by_setting.claim_note(tmp_path, None) == "the tables as the writer saw them: n=5 row 1.21"
    results_by_setting.keep_writer_note(tmp_path, "")  # a later run gave the writer none: built again from the record
    assert not (tmp_path / results_by_setting.WRITER_NOTE).exists()
    assert "2.705" in results_by_setting.claim_note(tmp_path, None)


def test_the_check_s_tables_leave_out_a_quantity_fi_left_out_and_stay_bounded(tmp_path: Path) -> None:
    from core import results_by_setting

    cells = [{"cell": {"n": n}, "key": f"n={n}",
              "metrics": {"score": {"values": [1.0 + n, 1.1 + n, 1.2 + n]}, "drift": {"values": [7.71, 7.72, 7.73]}}}
             for n in (5, 40)]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "trials.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (tmp_path / "needs").mkdir()
    (tmp_path / "needs" / "RESULT_CHECK.json").write_text(json.dumps({"removed_quantities": ["drift"], "note": "x"}),
                                                          encoding="utf-8")
    note = results_by_setting.claim_note(tmp_path, None)
    assert "score" in note and "drift" not in note and "7.72" not in note
    long = "".join(f"| row {i} | {'v' * 60} |\n" for i in range(2000))
    results_by_setting.keep_writer_note(tmp_path, long)
    shown = results_by_setting.claim_note(tmp_path, None)
    assert len(shown) <= results_by_setting.CLAIM_NOTE_MAX_CHARS + 100 and shown.endswith("results_by_setting.csv)")
    (tmp_path / results_by_setting.WRITER_NOTE).write_bytes(b"\xff\xfe broken")  # not text: built again
    assert "score" in results_by_setting.claim_note(tmp_path, None)


def test_a_run_with_no_figure_says_so_to_the_check(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    seen = _capture(eng)
    state = {"topic": "t", "paper_md": _paper(tmp_path, "# Paper\n\nNo figure was drawn.\n"), "analysis": {},
             "result_json": {"x": 1}, "literature": [], "figures": []}
    asyncio.run(eng._node_claim_check(state))  # type: ignore[arg-type]
    assert "FI's record holds no figure from this run" in seen[0]


def test_a_short_exact_quote_of_a_bound_is_in_its_source_and_a_shorter_or_changed_one_is_not() -> None:
    """A source often states a result in a few symbols (a bound, a percentage): a quote of 15 characters or more copied
    as written is the source's own words. Shorter than that it could be found in almost any source, and a changed number
    is still not in the source."""
    from core.engine import _quote_in_source

    source = ("Theorem 2. For every sample size n at least 40, the estimator satisfies\n"
              "BIASn < 0.0231 < eps, so the correction is needed. The error falls by 2.6% at 45 degrees.")
    assert _quote_in_source("BIASn < 0.0231 < eps", source)
    assert _quote_in_source("by 2.6% at 45 degrees", source)
    assert not _quote_in_source("BIASn < 0.0231", source)  # 14 characters
    assert not _quote_in_source("BIASn < 0.0213 < eps", source)
    assert not _quote_in_source("by 2.6% at 54 degrees", source)
    # As written, at any length: nothing allowed for a source's layout may change what a quote says.
    assert not _quote_in_source("the value is 103", "the value is 10^3")
    assert not _quote_in_source("therapist spoke", "the rapist spoke")
    assert not _quote_in_source("risk is 1/2 cases", "risk is 1 2 cases")


def test_fis_sentence_on_the_study_s_check_is_not_in_the_claim_check_s_account_of_the_method(tmp_path: Path) -> None:
    """FI states the study's check at finer settings itself, in its Run paragraph, which the claim check never judges
    (core/refinement_check.py::run_sentence; the paper's side is tested in test_run_facts_block): the claim check's
    account of the method does not carry that sentence either."""
    from core import frozen_protocol
    from core import refinement_check
    from core.engine import _claim_method_block

    protocol = {"grid": {"gain": [1.0, 2.0]}, "numerical_settings": {"dt_s": {"search": 0.01, "check": [0.005]}}}
    frozen_protocol.freeze(tmp_path, protocol, approved_by="test", source="test")
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text("def run_cell(cell):\n    return {}\n", encoding="utf-8")
    refinement_check.write(tmp_path, {"code_sha256": refinement_check._hidden.code_sha(tmp_path),
                                      "key": refinement_check.key(protocol), "status": "not_judged", "settings": {},
                                      "why": "the simulation uses random numbers"})
    block = _claim_method_block(tmp_path, {})  # type: ignore[arg-type]
    said = refinement_check.run_sentence(tmp_path, protocol)
    assert said and said not in block


def test_the_quote_lookup_tells_a_short_passage_from_one_the_source_does_not_have() -> None:
    """A quote whose every part the source has, but together under the minimum, is "short", not "absent": the reader
    named the right place, too briefly. The yes/no answer is unchanged."""
    from core.engine import _quote_in_source
    from core.engine_base import _QUOTE_MIN_CHARS, _quote_lookup

    source = "The outlet valve sets the drain rate of the tank. The level falls as 0.4182 . . . per hour."
    assert _quote_lookup("The outlet valve sets the drain rate", source) == ""
    assert _quote_lookup("valve sets", source) == "short"
    assert _quote_lookup("0.4182 . . . .", source) == "short"  # the spaced dots are set aside, as the lookup does
    assert _quote_lookup("valve opens", source) == "absent"
    assert _quote_lookup("words the tank never had at all", source) == "absent"
    assert _quote_lookup("valve sets ... wrong part", source) == "absent"  # a part not there, whatever the length
    assert _quote_lookup("", source) == "absent" and _quote_lookup(" ... ", source) == "absent"
    for quote in ("The outlet valve sets the drain rate", "valve sets", "valve opens", ""):
        assert _quote_in_source(quote, source) is (_quote_lookup(quote, source) == ""), quote
    assert len("valve sets") < _QUOTE_MIN_CHARS


def test_a_hyphen_at_a_line_end_is_read_each_way_it_can_be_printed() -> None:
    """A PDF's text does not say whether a hyphen at a line end cut a word or belongs to it: a right quote was refused."""
    from core.engine import _quote_in_source
    source = ("The valves open with an in-\nphase motion of both outlets, and one-\nand two-sided tests agree on the tran-\n"
              "sitions. The tank held 10-\n20 litres over the whole of the run.")
    for quote in ("open with an in-phase motion of both outlets", "one- and two-sided tests agree on the transitions",
                  "two-sided tests agree on the tran- sitions", "open with an inphase motion of both outlets",
                  "The tank held 10-20 litres over the whole"):
        assert _quote_in_source(quote, source), quote
    for quote in ("The tank held 1020 litres over the whole", "open with an in phase motion of both outlets",
                  "open with an out-of-phase motion of both outlets", "two-sided tests agree on the trans-itions"):
        assert not _quote_in_source(quote, source), quote


def test_only_the_corrected_passages_are_judged_and_every_other_claim_keeps_its_verdict(tmp_path: Path) -> None:
    """A reading of the whole paper lists every sentence again (42,000 characters, five minutes) to judge three of them."""
    kept, old, new = "The pump runs at 3 bar.", "The filter never clogs.", "The filter did not clog in the ten runs."
    eng = _engine(tmp_path)
    prompts: list[str] = []

    async def chat(prompt: str, *, node: str = "", **_kw) -> str:  # noqa: ANN003
        prompts.append(prompt)
        return json.dumps({"summary": "the one passage", "claims": [
            {"claim": "The filter did not clog in ten runs", "basis": "experiment", "fault": None, "evidence": "clogged: 0", "where": ["1.2"]},
            {"claim": "The pump runs at 3 bar", "basis": "unsupported", "fault": "wording", "evidence": "not asked", "where": ["1.1"]}]})

    eng._chat = chat  # type: ignore[assignment,method-assign]

    def earlier(claim: str, passage: str, basis: str) -> dict:
        return {"claim": claim, "basis": basis, "fault": "wording" if basis == "unsupported" else None, "about": None,
                "evidence": "", "where": [{"id": "1.1", "section": "Results", "passage": passage}]}

    state = {"topic": "pumps", "paper_md": _paper(tmp_path, f"# Paper\n\n## Results\n\n{kept} {new}\n"), "result_json": {"clogged": 0},
             "claim_grounding": {"summary": "the whole paper", "claims": [
                 earlier("The pump pressure is 3 bar", kept, "experiment"), earlier("The filter never clogs", old, "unsupported")]}}
    out = asyncio.run(eng._node_claim_check(state, [new]))  # type: ignore[arg-type]
    g = out["claim_grounding"]
    assert "judge only these passages of the paper: <<1.2>>." in prompts[0].splitlines()[0]
    assert [c["claim"] for c in g["claims"]] == ["The filter did not clog in ten runs", "The pump pressure is 3 bar"]
    assert g["unsupported"] == [] and g["summary"] == "the whole paper"
    assert [c["claim"] for c in out["read_now"]] == ["The filter did not clog in ten runs"]


def test_a_finding_the_short_reading_leaves_out_stands_unless_its_sentence_was_corrected(tmp_path: Path) -> None:
    """A passage is read again with the corrected one because it states the same claim; another finding on it that the reading
    does not mention is not cleared by that. One corrected in its sentence, whose table row has a verdict now, is."""
    row, old, new = "| pump | 3 bar |", "The pump runs well.", "The pump ran for ten hours."
    eng = _engine(tmp_path)

    async def chat(prompt: str, *, node: str = "", **_kw) -> str:  # noqa: ANN003
        return json.dumps({"summary": "s", "claims": [
            {"claim": "It ran for ten hours", "basis": "experiment", "fault": None, "evidence": "hours: 10", "where": ["1.1"]},
            {"claim": "The pump's pressure is 3 bar", "basis": "experiment", "fault": None, "evidence": "bar: 3", "where": ["1.4"]}]})

    eng._chat = chat  # type: ignore[assignment,method-assign]

    def bad(claim: str, *passages: str) -> dict:
        return {"claim": claim, "basis": "unsupported", "fault": "wording", "about": "study", "evidence": "no", "citation_index": None,
                "quote": "", "where": [{"id": "1", "section": "Results", "passage": p} for p in passages]}

    table = f"| part | value |\n|---|---|\n{row}"
    state = {"topic": "pumps", "paper_md": _paper(tmp_path, f"# Paper\n\n## Results\n\n{new}\n\n{table}\n"), "result_json": {"hours": 10},
             "claim_grounding": {"claims": [bad("The pump does what was asked of it", old, row), bad("This row is measured at sea level", row)]}}
    out = asyncio.run(eng._node_claim_check(state, [new, row]))  # type: ignore[arg-type]
    assert out["claim_grounding"]["unsupported"] == ["This row is measured at sea level"]
