"""Four ways the citation check could have damaged a paper or run out of calls, each with its scenario
(core/citation_support.py): a reworded sentence that changes the study's own number, a fallback that cuts the study's own
result, an edit that would change a heading or a figure and took every other fix down with it, and a paper with more
citations than one reply holds."""
from __future__ import annotations

import asyncio
import json
import math
import re

from core import citation_support as cs

FULL = "filler words " * 400


def _word(i: int) -> str:
    return "".join(chr(97 + int(d)) for d in str(i)) + "x"


def _src(label: str, text: str) -> cs.Source:
    return cs.Source(label=label, title=f"Source {label}", text=FULL + text, full=True)


def _run(paper: str, sources: dict[str, cs.Source], *, verdict, fixes=None, own=(), claim_unsupported=lambda s: False):
    """``verdict(sentence, label) -> bool | str`` (a quote means supported); ``fixes(id, sentence) -> dict | None``."""
    asked: list[int] = []
    saved: list[dict] = []

    async def judge(prompt: str) -> str:
        rows = re.findall(r"^(\S+) \| cites \[(\w+)\] \| (.*)$", prompt, re.M)
        asked.append(len(rows))
        out = []
        for pid, label, sentence in rows:
            v = verdict(sentence, label)
            out.append({"id": pid, "supported": bool(v), "quote": v if isinstance(v, str) else "", "why": "scripted"})
        return json.dumps({"verdicts": out})

    async def repair(prompt: str) -> str:
        out = []
        for sid, sentence in re.findall(r"^Item (\S+) \(\w+\): (.*)$", prompt, re.M):
            fix = (fixes or (lambda i, s: None))(sid, sentence)
            if fix:
                out.append({"id": sid, **fix})
        return json.dumps({"fixes": out})

    record = cs.new_record(paper, None)
    result = asyncio.run(cs.check_paper(
        paper, sources, own_numbers=cs.OwnNumbers(own), quote_ok=lambda q, s: q in s, judge=judge, repair=repair,
        record=record, save=lambda r: saved.append(json.loads(json.dumps(r))),
        judge_prompt=lambda a, srcs: "\n".join(f"{p} | cites [{lb}] | {' '.join(s.text.split())}" for p, s, lb in a),
        repair_prompt=lambda ts: "\n".join(f"Item {t['id']} ({t['kind']}): {' '.join(t['sentence'].split())}" for t in ts),
        claim_unsupported=claim_unsupported))
    return result, asked, record


def test_a_reworded_sentence_may_not_change_the_studys_own_number() -> None:
    paper = "# T\n\nWe achieved 95%, beating the baseline [1].\n"
    sources = {"1": _src("1", " the baseline reached 92% in the earlier work, so beating it is hard. ")}
    quote = "the baseline reached 92% in the earlier work"

    def fixes(sid, sentence):  # the fixer makes our result the source's number, and quotes the source for it
        return {"action": "reword", "source": "1", "quote": quote,
                "text": "We achieved 92%, beating the baseline [1]."}

    def verdict(sentence, label):
        return quote if ">" in sentence or "92%" in sentence else False

    result, _asked, _rec = _run(paper, sources, verdict=lambda s, lb: False, fixes=fixes, own=["95"])
    assert "92" not in result.paper and "95%" in result.paper, "the study's own result is kept as it is"
    assert result.counts["reworded"] == 0 and result.counts["citation_dropped"] == 1
    # a reword that keeps the number is allowed to stand (the reader then confirms it)
    ok = lambda sid, sentence: {"action": "reword", "source": "1", "quote": quote,
                                "text": "We achieved 95%, beating a baseline that reached 92% earlier [1]."}
    # a reword that keeps the number and adds a grounded source number may stand (the reader then confirms it)
    assert cs._validate_fix(cs.find_sites(paper)[0], {"labels": ["1"], "kept": []}, {**ok("", ""), "source": "1"},
                            sources, cs.OwnNumbers(["95"]), lambda q, s: q in s) is not None
    # one that drops it, or adds a second result of the study's, does not
    for text in ("We beat the baseline [1].", "We achieved 95% and 97%, beating the baseline [1]."):
        assert cs._validate_fix(cs.find_sites(paper)[0], {"labels": ["1"], "kept": []},
                                {"action": "reword", "source": "1", "quote": quote, "text": text},
                                sources, cs.OwnNumbers(["95", "97"]), lambda q, s: q in s) is None


def test_the_study_s_own_result_is_never_cut_out_of_a_sentence_that_also_states_a_source_number() -> None:
    sources = {"1": _src("1", " nothing about the topic is said here at all. ")}
    own = ["0.95"]
    # a clause that holds only the source's number can be cut cleanly
    paper = "# T\n\nThe coverage was 0.95, against 62% reported in earlier work [1].\n"
    result, _a, _r = _run(paper, sources, verdict=lambda s, lb: False, own=own)
    assert "The coverage was 0.95." in result.paper and "62" not in result.paper and "[1]" not in result.paper
    assert result.counts["clause_dropped"] == 1 and result.counts["sentence_dropped"] == 0
    # one that cannot be cut cleanly keeps the result, loses the citation, and says what is left in the paper
    paper = "# T\n\nCoverage 0.95 exceeded the 62% of earlier work [1].\n"
    result, _a, _r = _run(paper, sources, verdict=lambda s, lb: False, own=own)
    assert "0.95" in result.paper and "[1]" not in result.paper
    assert result.counts["sentence_dropped"] == 0 and result.counts["left_in_place"] == 1
    assert "62" in result.rows[0].note
    md = cs.render_md(cs.ledger(result, reader="r", same_model=False))
    assert "note: left in the paper" in md and "62" in md
    # a sentence with no result of the study and a source number still goes whole
    paper = "# T\n\nEarlier work reported 62% of cases [1].\n"
    result, _a, _r = _run(paper, sources, verdict=lambda s, lb: False, own=own)
    assert result.counts["sentence_dropped"] == 1 and "62" not in result.paper


def test_an_edit_that_would_change_a_heading_or_a_figure_does_not_take_the_other_fixes_down() -> None:
    paper = ("# T\n\nEarlier work reported 62% of cases [1]. A method detail with no number is attributed to a source [2].\n")
    sources = {"1": _src("1", " nothing here. "), "2": _src("2", " nothing here either. ")}

    def fixes(sid, sentence):
        if "62%" in sentence:  # this fix would put a figure into the paper
            return {"action": "reword", "source": "", "quote": "", "text": "Earlier work reported cases ![x](figures/x.png)."}
        return {"action": "drop_citation"}

    result, _a, _r = _run(paper, sources, verdict=lambda s, lb: False, fixes=fixes)
    assert "![x]" not in result.paper
    assert "A method detail with no number is attributed to a source." in result.paper, "the fix that was fine stands"
    assert "62%" not in result.paper, "the sentence whose fix was refused is settled by the rule, not left with a bare citation removed"
    assert result.counts["sentence_dropped"] == 1 and result.counts["citation_dropped"] == 1


def test_a_paper_with_many_citations_is_read_whole_within_the_calls_allowed() -> None:
    n = 130
    sentences = [f"Claim {_word(i)} about the subject is stated here [1]." for i in range(n)]
    paper = "# T\n\n" + "\n".join(f"- {s}" for s in sentences) + "\n"
    quote = "the subject is described in full here"
    sources = {"1": _src("1", f" {quote} ")}
    result, asked, record = _run(paper, sources, verdict=lambda s, lb: quote)
    assert sum(asked) >= n and max(asked) <= cs.BATCH_PAIRS
    assert len(asked) == math.ceil(n / cs.BATCH_PAIRS) and record["judge_calls"] == len(asked)
    assert result.counts["supported"] == n and result.counts["unchecked"] == 0 and result.clean
    assert result.paper == paper


def test_pairs_a_reply_leaves_out_are_asked_again_without_holding_up_the_others() -> None:
    n = cs.BATCH_PAIRS + 5
    paper = "# T\n\n" + "\n".join(f"- Claim {_word(i)} about the subject is stated here [1]." for i in range(n)) + "\n"
    quote = "the subject is described in full here"
    sources = {"1": _src("1", f" {quote} ")}
    first = {"done": False}

    def verdict(sentence, label):
        return quote

    # the reader answers only half of the first batch
    asked_ids: list[list[str]] = []

    async def judge(prompt: str) -> str:
        rows = re.findall(r"^(\S+) \| cites", prompt, re.M)
        asked_ids.append(rows)
        rows = rows[: len(rows) // 2] if not first["done"] else rows
        first["done"] = True
        return json.dumps({"verdicts": [{"id": r, "supported": True, "quote": quote} for r in rows]})

    async def repair(prompt: str) -> str:
        return "{}"

    record = cs.new_record(paper, None)
    result = asyncio.run(cs.check_paper(
        paper, sources, own_numbers=cs.OwnNumbers(), quote_ok=lambda q, s: q in s, judge=judge, repair=repair,
        record=record, save=lambda r: None,
        judge_prompt=lambda a, srcs: "\n".join(f"{p} | cites [{lb}] | x" for p, s, lb in a), repair_prompt=lambda ts: ""))
    assert result.counts["supported"] == n and result.counts["unchecked"] == 0
    assert len(asked_ids) <= 3


def test_a_fixer_may_not_drop_a_sentence_that_carries_the_study_s_own_result() -> None:
    paper = "# T\n\nWe achieved 95%, beating the baseline [1].\n"
    sources = {"1": _src("1", " an unrelated text. ")}
    site = cs.find_sites(paper)[0]
    drop = {"action": "drop_sentence", "source": "", "quote": "", "text": ""}
    assert cs._validate_fix(site, {"labels": ["1"], "kept": []}, drop, sources, cs.OwnNumbers(["95"]),
                            lambda q, s: q in s) is None  # refused: the rule settles it and keeps the result
    assert cs._validate_fix(site, {"labels": ["1"], "kept": []}, drop, sources, cs.OwnNumbers(),
                            lambda q, s: q in s) == {"action": "drop_sentence", "text": ""}  # no own result: may go
    result, _asked, _rec = _run(paper, sources, verdict=lambda s, lb: False,
                                fixes=lambda sid, sentence: drop, own=["95"])
    assert "95%" in result.paper


def _reworded(text: str, new: str, source: str, own: list[str]) -> str:
    """Why FI refuses the new wording of a sentence of a paper whose results FI fills in; ``""`` when it may stand."""
    site = cs.find_sites(text + "\n")[0]
    fix = {"action": "reword", "source": "1", "quote": "", "text": new}
    return cs._judge_fix(site, {"labels": ["1"], "kept": []}, {**fix, "source": ""}, {"1": _src("1", source)},
                         cs.own_here(cs.OwnNumbers(own), text), lambda q, s: q in s, filled=True)[1]


def test_a_new_wording_may_state_a_number_of_the_source_that_the_study_holds_too() -> None:
    """The source's PDF set "about 3.4" as "B3.4". The study's own plan names 3.4 as well, so the number was taken for a
    result of the study put into a sentence about another work."""
    old = "Those authors note that at this loss no crust can form [1]."
    new = "Those authors note that at a loss of about 3.4 grains per plate no crust can form [1]."
    source = "Only B16% of the plates and B27% of the jars cracked; with a loss of B3.4 grains per plate no crust can form"
    assert _reworded(old, new, source, ["3.4"]) == ""
    # the source holds the number only inside another one: it is the study's, and the source does not say it
    refused = "the new wording changes a result of the study"
    assert _reworded(old, new, source.replace("B3.4", "B13.45"), ["3.4"]) == refused
    # nor as the number of a reference, nor in the name of a batch
    for other in ("no crust can form, as other bakers report [34]", "no crust can form on batch B34"):
        assert _reworded(old, new.replace("3.4", "34"), other, ["34"]) == refused
    # a result FI filled in stays exactly as it is, whatever the source says
    value = "<!-- fi:v {{v:loss}} -->2.9<!-- /fi:v -->"
    held = f"Our loss is {value} grains, against the loss of that work [1]."
    assert _reworded(held, "Our loss is 3.4 grains, against the loss of that work [1].", source,
                     ["3.4", "2.9"]) == refused


BARE = "Those authors note that the crust keeps the rain out [1]."


def _left(sentence: str = BARE, *, verdict=lambda s, lb: False, fixes=None, own=(), after: str = " The plates were dried.",
          source: str = " the plates were weighed every hour. "):
    return _run(f"# T\n\nWe dried plates in an oven. {sentence}{after}\n", {"1": _src("1", source)}, verdict=verdict, own=own,
                fixes=fixes or (lambda sid, s: {"action": "reword", "source": "", "quote": "", "text": "It is dry [1]."}))[0]


def test_a_sentence_left_without_its_source_is_named_for_the_reading_after_the_check() -> None:
    bare = BARE.replace(" [1]", "")
    result = _left()
    assert bare in result.paper and result.unsourced == [bare]
    # not the paper's own statement (the repair says so), nor one with a result of the study, nor one the next sentence needs
    assert _left(fixes=lambda sid, s: {"action": "drop_citation"}).unsourced == []
    assert _left("Our loss of 4.25 is that of the crust in earlier work [1].", own=["4.25"]).unsourced == []
    assert _left(after=" It holds for 30 plates.").unsourced == []
    # nor one whose source the reader found to say it, with a passage FI could not find: that says nothing of the source
    assert _left(verdict=lambda s, lb: "words the source never had" if s == BARE else False).unsourced == []
    # nor one the repair moved with a passage FI could not find
    assert _left(fixes=lambda sid, s: {"action": "cite_other", "source": "1", "quote": "words the source never had"}).unsourced == []
    # nor one a call about it failed or left out: the repair, or the last look at a new wording that said the right thing
    def down(*_a):
        raise RuntimeError("provider down")
    assert _left(fixes=down).unsourced == [] and _left(fixes=lambda sid, s: {"action": "?"}).unsourced == []
    assert _left(verdict=lambda s, lb: False if s == BARE else down()).unsourced == []
    # nor one a rule settled without a reading of its source
    assert _left("Those authors note that 35.5 plates crack [1].").unsourced == []
    # a citation that stands leaves nothing bare
    assert _left(verdict=lambda s, lb: "the plates were weighed every hour").unsourced == []


def test_a_bare_sentence_nothing_backs_is_taken_out_and_one_the_later_reading_backs_stays() -> None:
    from core.engine_base import _CLAIM_FAULTS_TAKEN_OUT

    bare, other = BARE.replace(" [1]", ""), "The plates were dried."
    def claim(passage: str, **more) -> dict:
        return {"claim": passage, "basis": "unsupported", "fault": "wording", "not_said": True, "where": [{"passage": passage}], **more}
    claims = [claim(bare), claim(other), {**claim(bare), "where": [{"passage": bare}, {"passage": other}]}, {**claim(bare), "where": []}]
    faults = [c["fault"] for c in cs.rests_on_nothing(claims, [bare])]
    assert faults == ["no_source", "wording", "wording", "wording"]
    # a sentence goes whole, so anything else said about it keeps it: backed, about the study, or not answered by the reading
    for more in ({"basis": "citation", "fault": None}, {"basis": "experiment", "fault": None}, {"about": "study"}, {"fault": "scope"},
                 {"not_said": False}):
        kept = [claim(bare), claim(bare, **more)]
        assert cs.rests_on_nothing(kept, [bare]) == kept, more
    assert "no_source" in _CLAIM_FAULTS_TAKEN_OUT and claims[0]["fault"] == "wording", "the caller's claims are not changed"
    assert [c["fault"] for c in cs.rests_on_nothing(claims, [])] == [c["fault"] for c in claims]
