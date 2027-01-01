"""The parts of the citation check that need no model (core/citation_support.py): which sentences cite which sources, the
rules that only ever say "unsupported", how a sentence's brackets are rewritten, and the bounds on the calls."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from core import citation_support as cs

PAPER = """# Title

## Introduction
First, a sentence about a method [1, 3]. A second one cites a range [2-4], and a web page [W2]. Code like `x[1]` and
math like $a_{[2]}$ and a link [text](http://x.org) and an interval [0, 1] and a year [1995] are not citations.

- A list item that cites [5].

| a | b |
|---|---|
| cell [6] | x |

## References

1. Somebody (2000). A paper.
"""


def _src(label: str, title: str, text: str, *, full: bool = False) -> cs.Source:
    return cs.Source(label=label, title=title, text=text, full=full)


def test_every_sentence_that_cites_is_listed_with_every_source_it_names() -> None:
    sites = cs.find_sites(PAPER)
    assert [s.labels for s in sites] == [["1", "3"], ["2", "3", "4", "W2"], ["5"], ["6"]]
    assert [s.kind for s in sites] == ["prose", "prose", "list", "table"]
    assert all(PAPER[s.start:s.end] == s.text for s in sites), "a site is an exact span of the paper"
    # nothing in the reference list is a site
    assert all(s.end <= cs.references_start(PAPER) for s in sites)


def test_the_same_sentence_twice_is_two_sites() -> None:
    sites = cs.find_sites("A sentence [1]. Another one here. A sentence [1].\n")
    assert len(sites) == 2 and sites[0].key != sites[1].key


def test_brackets_are_rewritten_without_touching_the_rest() -> None:
    assert cs.rewrite_brackets("A claim [1, 5, 6].", remove={"5", "6"}) == "A claim [1]."
    assert cs.rewrite_brackets("A claim [3].", remove={"3"}) == "A claim."
    assert cs.rewrite_brackets("A claim [3].", remove={"3"}, add=["7"]) == "A claim [7]."
    assert cs.rewrite_brackets("A claim.", remove=set(), add=["7"]) == "A claim [7]."
    assert cs.rewrite_brackets("A claim [1] and `x[1]`.", remove={"1"}) == "A claim and `x[1]`."
    assert cs.rewrite_brackets("A claim [2, 3, 4, W1].", remove={"3"}) == "A claim [2, 4, W1]."
    # a list of brackets keeps its last joint, and parentheses that held only citations go with them
    assert cs.rewrite_brackets("Two groups ([8], [7]).", remove={"7", "8"}) == "Two groups."
    assert cs.rewrite_brackets("Two groups ([8], [7]).", remove={"8"}) == "Two groups ([7])."
    assert cs.rewrite_brackets("As in [2], [3] or [4] here.", remove={"4"}) == "As in [2] or [3] here."
    assert cs.rewrite_brackets("As in [2], [3] or [4] here.", remove={"2"}) == "As in [3] or [4] here."
    assert cs.rewrite_brackets("Two groups (see text) [8].", remove={"8"}) == "Two groups (see text)."


def test_numbers_a_sentence_states_are_the_ones_a_source_must_show() -> None:
    nums = cs._numbers("It rose to 4,824.8 J/mol (95% CI) in 1995, with 3 sites and $x = 12$ [4].")
    assert nums == ["4824.8", "95"]
    own = cs.OwnNumbers(["4824.8", "0.9503"])
    assert "4824.8" in own and "95" in own and "12.5" not in own


def test_a_retracted_or_textless_source_supports_nothing() -> None:
    site = cs.Site(0, 0, "It is known [1].", ["1"], "prose")
    assert "retracted" in cs.pre_problem(site, "1", cs.Source("1", "T", "text", retracted=True), cs.OwnNumbers())
    assert "no text" in cs.pre_problem(site, "1", cs.Source("1", "T", "", full=False), cs.OwnNumbers())
    assert "not one of the paper's sources" in cs.pre_problem(site, "9", None, cs.OwnNumbers())


def test_a_source_of_a_title_only_is_title_only_and_a_full_text_is_not_judged_by_its_shape() -> None:
    assert _src("1", "A Title", "A Title").kind() == "title only"
    assert _src("1", "A Title", "A Title\n\nA short blurb.").kind() == "title only"
    assert _src("1", "A Title", "x " * 4000, full=True).kind() == "full text"
    abstract = "A Title\n\n" + " ".join(f"This is sentence number {i} of an abstract that says something real." for i in range(5))
    assert _src("1", "A Title", abstract).kind() == "abstract"
    contents = "A Title\n\nPreface. Introduction. Simple Linear Regression. Multiple Regression. Model Adequacy. References. Index."
    assert _src("1", "A Title", contents + " " + contents).kind() == "snippet or contents list"


def test_a_prose_abstract_is_not_refused_for_its_wording() -> None:
    abstract = "A Title\n\n" + " ".join(
        f"The method estimates the rate constant and reports its uncertainty in case {i} of the study." for i in range(5))
    src = _src("1", "A Title", abstract)
    site = cs.Site(0, 0, "Estimating rate constants carefully requires reporting uncertainty intervals alongside [1].", ["1"], "prose")
    assert cs.pre_problem(site, "1", src, cs.OwnNumbers()) == ""


def test_replies_are_read_leniently_and_only_for_the_ids_asked() -> None:
    reply = '```json\n{"verdicts": [{"id": "a", "supported": "yes", "quote": "x y"}, {"id": "b", "supported": "maybe"}, {"id": "zz", "supported": true}]}\n```'
    got = cs.parse_verdicts(reply, {"a", "b"})
    assert set(got) == {"a"} and got["a"]["supported"] is True
    fixes = cs.parse_fixes('{"fixes": [{"id": "s", "action": "Drop_Citation"}, {"id": "t", "action": "delete everything"}]}', {"s", "t"})
    assert set(fixes) == {"s"} and fixes["s"]["action"] == "drop_citation"
    assert cs.parse_verdicts("not json", {"a"}) == {} and cs.parse_fixes("", {"a"}) == {}


def _check(paper: str, sources: dict[str, cs.Source], judge, repair, record: dict, saved: list, **kw):
    return asyncio.run(cs.check_paper(
        paper, sources, own_numbers=kw.get("own", cs.OwnNumbers()), quote_ok=lambda q, s: q in s, judge=judge, repair=repair,
        record=record, save=lambda r: saved.append(json.loads(json.dumps(r))),
        judge_prompt=lambda asked, srcs: "\n".join(f"{p} | cites [{l}] | {s.text}" for p, s, l in asked),
        repair_prompt=lambda targets: json.dumps([t["id"] for t in targets]),
        claim_unsupported=kw.get("claim_unsupported", lambda s: False)))


FULL = "x " * 3000


def test_a_reply_that_leaves_a_pair_out_is_asked_once_more_and_then_the_citation_is_unchecked() -> None:
    paper = "A first claim about it [1]. A second claim about it [2].\n"
    sources = {"1": _src("1", "One", FULL + "the first passage is here", full=True),
               "2": _src("2", "Two", FULL + "the second passage is here", full=True)}
    asked: list[str] = []

    async def judge(prompt: str) -> str:
        asked.append(prompt)
        pid = prompt.splitlines()[0].split(" | ")[0]
        return json.dumps({"verdicts": [{"id": pid, "supported": True, "quote": "the first passage is here"}]}) if "[1]" in prompt.splitlines()[0] else "{}"

    async def repair(prompt: str) -> str:
        raise AssertionError("nothing was found unsupported")

    saved: list[dict] = []
    rec = cs.new_record(paper, None)
    result = _check(paper, sources, judge, repair, rec, saved)
    assert len(asked) == cs.MAX_JUDGE_CALLS, "the pair it left out was asked about once more, and no more"
    assert result.counts["supported"] == 1 and result.counts["unchecked"] == 1 and not result.clean
    assert result.paper == paper, "an unchecked citation is not removed on a guess"


def test_the_calls_are_counted_before_they_are_made_and_capped_for_the_quest() -> None:
    paper = "A claim about it [1].\n"
    sources = {"1": _src("1", "One", FULL + "no", full=True)}
    seen: list[int] = []
    saved: list[dict] = []

    async def judge(prompt: str) -> str:
        seen.append(saved[-1]["judge_calls"])
        raise RuntimeError("down")

    async def repair(prompt: str) -> str:
        raise AssertionError

    rec = cs.new_record(paper, None)
    result = _check(paper, sources, judge, repair, rec, saved)
    assert seen == [1] and result.judge_failed and result.counts["unchecked"] == 1 and result.paper == paper
    # a quest that has spent its calls on other papers asks for none
    spent = cs.new_record(paper, {"calls_in_quest": cs.MAX_CALLS_IN_QUEST})
    calls: list[str] = []

    async def judge2(prompt: str) -> str:
        calls.append(prompt)
        return "{}"

    result = _check(paper, sources, judge2, repair, spent, [])
    assert calls == [] and result.counts["unchecked"] == 1


def test_a_passage_that_is_not_in_the_source_does_not_back_the_sentence() -> None:
    paper = "A claim about it [1].\n"
    sources = {"1": _src("1", "One", FULL + "the real words", full=True)}

    async def judge(prompt: str) -> str:
        pid = prompt.split(" | ")[0]
        return json.dumps({"verdicts": [{"id": pid, "supported": True, "quote": "words the source never had"}]})

    async def repair(prompt: str) -> str:
        return json.dumps({"fixes": []})

    result = _check(paper, sources, judge, repair, cs.new_record(paper, None), [])
    assert result.counts["found_unsupported"] == 1 and "[1]" not in result.paper
    assert result.rows[0].problem == "the passage named is not in the retrieved text of [1]"


# --- a passage in the source but too short: the reader is asked once more, not the repair ---------------------------

TANK = FULL + ("The outlet valve sets the drain rate of the tank, and the level falls by the same share each hour. "
               "A wider valve empties it sooner. Section 4.2 lists the gauges.")
TANK_PAPER = "The drain rate is set by the outlet valve [1]. Wider valves empty a tank sooner [2].\n"
LONG = "The outlet valve sets the drain rate of the tank"


def _short_check(judge, repair, record: dict, saved: list, prompts: list, paper: str = TANK_PAPER) -> cs.Result:
    """The check as the engine wires it: the real lookup refuses a short quote, and tells a short one from an absent one."""
    from core.engine_base import _QUOTE_MIN_CHARS, _quote_in_source, _quote_lookup

    def judge_prompt(asked, srcs, short=None):
        prompts.append({"pids": [p for p, _s, _l in asked], "short": dict(short or {})})
        return "\n".join(f"{p} | cites [{lb}] | {s.text}" + (f" | SHORT {short[p]}" if short and p in short else "")
                         for p, s, lb in asked)

    sources = {"1": _src("1", "One", TANK, full=True), "2": _src("2", "Two", TANK, full=True)}
    return asyncio.run(cs.check_paper(
        paper, sources, own_numbers=cs.OwnNumbers(), quote_ok=_quote_in_source,
        quote_short=lambda q, t: _quote_lookup(q, t) == "short", quote_min_chars=_QUOTE_MIN_CHARS, judge=judge,
        repair=repair, record=record,
        save=lambda r: saved.append(json.loads(json.dumps(r))), judge_prompt=judge_prompt,
        repair_prompt=lambda targets: json.dumps({t["id"]: t["why"] for t in targets})))


def _tank_pids(paper: str = TANK_PAPER) -> tuple[str, str]:
    one, two = cs.find_sites(paper)
    return cs.pair_key(one, "1"), cs.pair_key(two, "2")


def _scripted(first_quote: str, second: dict | None, calls: list[str], paper: str = TANK_PAPER):
    """Reply 1: pair one supported with ``first_quote``, pair two supported with a long exact passage; reply 2 (and any
    after it): ``second`` for each pair asked (None: the reply leaves it out)."""
    p1, p2 = _tank_pids(paper)

    async def judge(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps({"verdicts": [{"id": p1, "supported": True, "quote": first_quote},
                                            {"id": p2, "supported": True, "quote": "A wider valve empties it sooner"}]})
        asked = [line.split(" | ")[0] for line in prompt.splitlines()]
        return json.dumps({"verdicts": [dict(second, id=pid) for pid in asked] if second else []})
    return judge


def _row(result: cs.Result, label: str) -> cs.Row:
    return next(r for r in result.rows if r.label == label and not r.action.startswith("added"))


def test_a_supported_verdict_with_a_short_passage_in_the_source_is_asked_once_more_and_stands_on_a_longer_one() -> None:
    calls: list[str] = []
    prompts: list[dict] = []
    repairs: list[str] = []

    async def repair(prompt: str) -> str:
        repairs.append(prompt)
        return json.dumps({"fixes": []})

    rec = cs.new_record(TANK_PAPER, None)
    result = _short_check(_scripted("valve sets", {"supported": True, "quote": LONG}, calls), repair, rec, [], prompts)
    p1, _p2 = _tank_pids()
    assert len(calls) == 2 and repairs == [], "one more question to the reader, none to the repair"
    assert prompts[1] == {"pids": [p1], "short": {p1: "valve sets"}}, "only that pair, with the passage it gave"
    assert result.counts["supported"] == 2 and result.paper == TANK_PAPER and result.clean
    assert _row(result, "1").passage == LONG
    assert rec["judge_calls"] == 2 and rec["short"] == {p1: "valve sets"}


def _unsupported_run(first_quote: str, second: dict | None, record: dict | None = None,
                     paper: str = TANK_PAPER) -> tuple[cs.Result, list, list]:
    calls: list[str] = []
    repairs: list[str] = []

    async def repair(prompt: str) -> str:
        repairs.append(prompt)
        return json.dumps({"fixes": []})

    rec = record if record is not None else cs.new_record(paper, None)
    return _short_check(_scripted(first_quote, second, calls, paper), repair, rec, [], [], paper), calls, repairs


def test_a_short_passage_the_source_does_not_have_is_refused_at_once_and_not_asked_again() -> None:
    result, calls, repairs = _unsupported_run("valve opens", {"supported": True, "quote": LONG})
    assert len(calls) == 1 and len(repairs) == 1
    assert _row(result, "1").problem == "the passage named is not in the retrieved text of [1]"
    assert result.counts["found_unsupported"] == 1 and _row(result, "2").status == "supported"


def test_a_short_passage_found_by_chance_ends_unsupported_when_the_second_answer_says_false() -> None:
    """The sentence names a section the source does not have; the short passage the reader gave is in the source only
    inside a longer name ("Section 4" of "Section 4.2"). Taking it as backing would accept a support nobody showed: it is
    asked once more, and the second answer decides."""
    from core.engine_base import _quote_lookup

    paper = "Section 4 of the note proves that the level falls in a straight line [1]. Wider valves empty a tank sooner [2].\n"
    assert _quote_lookup("Section 4", TANK) == "short" and "Section 4 " not in TANK
    result, calls, repairs = _unsupported_run("Section 4", {"supported": False, "quote": "", "why": "no such section"},
                                              paper=paper)
    assert len(calls) == 2 and len(repairs) == 1
    assert _row(result, "1").problem == "no such section" and result.counts["found_unsupported"] == 1


def test_a_longer_passage_the_source_does_not_have_on_the_second_answer_is_refused() -> None:
    result, calls, _repairs = _unsupported_run("valve sets", {"supported": True, "quote": "The inlet valve sets the drain rate"})
    assert len(calls) == 2
    assert _row(result, "1").problem == "the passage named is not in the retrieved text of [1]"


def test_a_passage_still_short_on_the_second_answer_is_refused_for_its_length_and_not_asked_a_third_time() -> None:
    from core.engine_base import _QUOTE_MIN_CHARS

    result, calls, repairs = _unsupported_run("valve sets", {"supported": True, "quote": "drain rate"})
    assert len(calls) == 2 and len(repairs) == 1
    why = _row(result, "1").problem
    assert why == (f"the passage named ('drain rate') is in the retrieved text of [1] but has under {_QUOTE_MIN_CHARS} "
                   f"characters; a passage needs at least {_QUOTE_MIN_CHARS}")
    assert why in repairs[0], "the repair is told the true reason, not that the passage is missing"


def test_a_short_passage_with_no_call_left_is_refused_for_its_length_without_a_call() -> None:
    rec = cs.new_record(TANK_PAPER, {"calls_in_quest": cs.MAX_CALLS_IN_QUEST - 1})
    result, calls, _repairs = _unsupported_run("valve sets", {"supported": True, "quote": LONG}, rec)
    assert len(calls) == 1, "the quest's calls ran out after the first"
    assert "is in the retrieved text of [1] but has under" in _row(result, "1").problem
    assert result.counts["unchecked"] == 0


def test_a_resumed_check_asks_only_the_held_pair_once_and_with_both_calls_spent_asks_nothing() -> None:
    p1, p2 = _tank_pids()

    def held(calls_spent: int) -> dict:
        rec = cs.new_record(TANK_PAPER, None)
        rec.update(judged={p2: {"supported": True, "quote": "A wider valve empties it sooner", "why": ""}},
                   short={p1: "valve sets"}, judge_calls=calls_spent, judge_cap=2, calls_in_quest=calls_spent)
        return rec

    calls: list[str] = []
    prompts: list[dict] = []

    async def judge(prompt: str) -> str:
        calls.append(prompt)
        return json.dumps({"verdicts": [{"id": p1, "supported": True, "quote": LONG}]})

    async def repair(prompt: str) -> str:
        raise AssertionError("nothing is unsupported")

    result = _short_check(judge, repair, held(1), [], prompts)
    assert prompts == [{"pids": [p1], "short": {p1: "valve sets"}}], "only the held pair, once, with its passage"
    assert len(calls) == 1 and result.counts["supported"] == 2

    calls2: list[str] = []

    async def repair2(prompt: str) -> str:
        return json.dumps({"fixes": []})

    result = _short_check(_scripted("unused", None, calls2), repair2, held(2), [], [])
    assert calls2 == [] and "but has under" in _row(result, "1").problem and result.counts["unchecked"] == 0


def test_a_failed_second_question_leaves_the_held_verdict_refused_for_its_length_and_the_rest_repaired() -> None:
    p1, p2 = _tank_pids()
    calls: list[str] = []
    repairs: list[str] = []

    async def judge(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps({"verdicts": [{"id": p1, "supported": True, "quote": "valve sets"},
                                            {"id": p2, "supported": False, "quote": "", "why": "no such claim"}]})
        raise RuntimeError("down")

    async def repair(prompt: str) -> str:
        repairs.append(prompt)
        return json.dumps({"fixes": []})

    rec = cs.new_record(TANK_PAPER, None)
    result = _short_check(judge, repair, rec, [], [])
    assert len(calls) == 2 and len(repairs) == 1, "a failed re-ask does not stop the repair of the rest"
    assert not result.judge_failed and result.counts["unchecked"] == 0
    assert "but has under" in _row(result, "1").problem and _row(result, "2").problem == "no such claim"
    assert rec["judge_error"].startswith("RuntimeError")


THREE = TANK_PAPER + "The level falls by the same share each hour [1].\n"


def test_a_failed_call_that_held_a_short_passage_and_a_pair_never_answered_leaves_the_check_failed() -> None:
    """(a) The reply left one pair out and backed the other with a passage too short; the next call fails. The left-out
    pair has no verdict, so the check failed and nothing is repaired."""
    p1, _p2 = _tank_pids()
    calls: list[str] = []

    async def judge(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps({"verdicts": [{"id": p1, "supported": True, "quote": "valve sets"}]})
        raise RuntimeError("down")

    async def repair(prompt: str) -> str:
        raise AssertionError("a failed check repairs nothing")

    result = _short_check(judge, repair, cs.new_record(TANK_PAPER, None), [], [])
    assert len(calls) == 2 and result.judge_failed and result.counts["unchecked"] == 1


def test_a_failed_call_of_held_pairs_only_leaves_the_check_failed_while_pairs_after_it_wait(monkeypatch) -> None:
    """A resumed record whose first waiting pairs are all held: the call asking them fails while a pair after them was
    never answered. That pair has no verdict, so the check failed (looking at the failed call alone said it had not)."""
    monkeypatch.setattr(cs, "BATCH_PAIRS", 1)
    p1, _p2 = _tank_pids()
    rec = cs.new_record(TANK_PAPER, None)
    rec.update(short={p1: "valve sets"})

    async def judge(prompt: str) -> str:
        raise RuntimeError("down")

    async def repair(prompt: str) -> str:
        raise AssertionError("a failed check repairs nothing")

    prompts: list[dict] = []
    result = _short_check(judge, repair, rec, [], prompts)
    assert prompts == [{"pids": [p1], "short": {p1: "valve sets"}}]
    assert result.judge_failed and result.counts["unchecked"] == 1


def test_a_held_pair_rides_in_a_later_call_with_pairs_asked_for_the_first_time(monkeypatch) -> None:
    """(b) A paper read in several calls: the pair held for a short passage goes to the back of the queue and is asked in
    the next call together with the pairs not yet read, with the note on its line only."""
    monkeypatch.setattr(cs, "BATCH_PAIRS", 2)
    sites = cs.find_sites(THREE)
    p1, p2, p3 = (cs.pair_key(sites[0], "1"), cs.pair_key(sites[1], "2"), cs.pair_key(sites[2], "1"))
    calls: list[str] = []
    prompts: list[dict] = []

    async def judge(prompt: str) -> str:
        calls.append(prompt)
        asked = [line.split(" | ")[0] for line in prompt.splitlines()]
        if len(calls) == 1:
            return json.dumps({"verdicts": [{"id": p1, "supported": True, "quote": "valve sets"},
                                            {"id": p3, "supported": True,
                                             "quote": "the level falls by the same share each hour"}]})
        return json.dumps({"verdicts": [{"id": pid, "supported": True, "quote": LONG if pid == p1 else
                                         "A wider valve empties it sooner"} for pid in asked]})

    async def repair(prompt: str) -> str:
        raise AssertionError("nothing is unsupported")

    rec = cs.new_record(THREE, None)
    result = _short_check(judge, repair, rec, [], prompts, THREE)
    assert prompts[1] == {"pids": [p2, p1], "short": {p1: "valve sets"}}, "a source's sentences are asked together"
    assert len(calls) == 2 and result.counts["supported"] == 3 and rec["judge_calls"] == 2


def test_a_held_pair_the_second_reply_leaves_out_is_refused_for_its_length_with_no_call_left() -> None:
    """(c) The re-ask's reply says nothing of the held pair and no call is left: its first verdict is filed and refused
    for the passage's length, never left unchecked."""
    result, calls, repairs = _unsupported_run("valve sets", None)
    assert len(calls) == 2 and len(repairs) == 1
    assert "is in the retrieved text of [1] but has under" in _row(result, "1").problem
    assert result.counts["unchecked"] == 0


def test_a_record_an_older_fi_wrote_with_a_short_passage_filed_asks_nothing_and_gives_the_true_reason() -> None:
    """(d) A check resumed from a record written before short passages were held: the short "supported" is already
    filed and one call is spent. Nothing is asked again; the passage is refused with the reason it now has."""
    p1, p2 = _tank_pids()
    rec = cs.new_record(TANK_PAPER, None)
    rec.update(judged={p1: {"supported": True, "quote": "valve sets", "why": ""},
                       p2: {"supported": True, "quote": "A wider valve empties it sooner", "why": ""}},
               judge_calls=1, judge_cap=2, calls_in_quest=1)
    calls: list[str] = []
    repairs: list[str] = []

    async def judge(prompt: str) -> str:
        calls.append(prompt)
        return json.dumps({"verdicts": []})

    async def repair(prompt: str) -> str:
        repairs.append(prompt)
        return json.dumps({"fixes": []})

    result = _short_check(judge, repair, rec, [], [])
    assert calls == [] and rec["judge_calls"] == 1 and "short" not in rec
    assert "is in the retrieved text of [1] but has under" in _row(result, "1").problem and len(repairs) == 1


def test_the_repairs_short_passage_is_refused_for_its_length_and_the_record_keeps_why() -> None:
    """The repair rewords the sentence and backs it with a passage the source has but too short: the fix is refused as
    before, and the record says why (it said nothing, and the sentence went with no reason kept)."""
    p1, p2 = _tank_pids()
    sk = cs.find_sites(TANK_PAPER)[0].key

    async def judge(prompt: str) -> str:
        return json.dumps({"verdicts": [{"id": p1, "supported": False, "quote": "", "why": "no such rate"},
                                        {"id": p2, "supported": True, "quote": "A wider valve empties it sooner"}]})

    async def repair(prompt: str) -> str:
        return json.dumps({"fixes": [{"id": sk, "action": "reword", "source": "1", "quote": "valve sets",
                                      "text": "The outlet valve sets how fast it drains [1]."}]})

    rec = cs.new_record(TANK_PAPER, None)
    result = _short_check(judge, repair, rec, [], [])
    assert _row(result, "1").status != "reworded"
    assert rec["fixes"][sk]["refused"].startswith("the passage named ('valve sets') is in the retrieved text of [1] "
                                                  "but has under")
    assert "refused" not in json.dumps({k: v for k, v in rec["fixes"].items() if k != sk})


def test_the_length_named_in_the_reason_is_the_one_the_caller_passes() -> None:
    src = _src("1", "One", TANK, full=True)
    short = lambda q, t: True  # noqa: E731
    assert "under 30 characters; a passage needs at least 30" in cs.post_problem("valve sets", src, lambda q, t: False,
                                                                                 short, 30)
    assert cs.post_problem("valve sets", src, lambda q, t: False, short).endswith("but too short to show which passage "
                                                                                  "was meant")


def test_without_the_short_lookup_the_check_is_as_before() -> None:
    """The callers that pass no ``quote_short`` (and their 2-argument prompt builders) see no change."""
    p1, _p2 = _tank_pids()
    calls: list[str] = []

    async def repair(prompt: str) -> str:
        return json.dumps({"fixes": []})

    from core.engine_base import _quote_in_source

    result = asyncio.run(cs.check_paper(
        TANK_PAPER, {"1": _src("1", "One", TANK, full=True), "2": _src("2", "Two", TANK, full=True)},
        own_numbers=cs.OwnNumbers(), quote_ok=_quote_in_source, judge=_scripted("valve sets", None, calls),
        repair=repair, record=cs.new_record(TANK_PAPER, None), save=lambda r: None,
        judge_prompt=lambda asked, srcs: "\n".join(f"{p} | cites [{lb}] | {s.text}" for p, s, lb in asked),
        repair_prompt=lambda targets: "{}"))
    assert len(calls) == 1
    assert _row(result, "1").problem == "the passage named is not in the retrieved text of [1]"


def _drop_run(paper: str) -> cs.Result:
    sources = {"1": _src("1", "One", FULL + "something else entirely", full=True)}

    async def judge(prompt: str) -> str:
        pid = prompt.splitlines()[0].split(" | ")[0]
        return json.dumps({"verdicts": [{"id": pid, "supported": False, "why": "not there"}]})

    async def repair(prompt: str) -> str:
        return json.dumps({"fixes": [{"id": i, "action": "drop_sentence"} for i in json.loads(prompt)]})

    return _check(paper, sources, judge, repair, cs.new_record(paper, None), [])


def test_a_sentence_taken_out_does_not_leave_the_next_one_pointing_at_nothing() -> None:
    paper = ("Intro sentence.\n\nHolm and adaptive procedures would close the gap [1]. Neither was run, so we claim nothing. "
             "Another point.\n")
    out = _drop_run(paper)
    assert "Holm" not in out.paper and "Neither" not in out.paper, out.paper
    assert "Another point." in out.paper and "Intro sentence." in out.paper


def test_a_sentence_something_refers_back_to_stays_when_the_referrer_cannot_go() -> None:
    paper = "Holm would close the gap [1]. Neither was run, and the gap is 0.25 here.\n"
    out = _drop_run(paper)
    assert "Neither was run, and the gap is 0.25 here." in out.paper
    assert "[1]" not in out.paper, "only the citation went"


def test_a_sentence_nothing_refers_back_to_is_still_taken_out_alone() -> None:
    out = _drop_run("Holm would close the gap [1]. The study ran BH only.\n")
    assert out.paper.strip() == "The study ran BH only."


_DANGLING = ("BH's proof of FDR control for independent statistics is in [2]. "
             "We did not verify the equality itself against the text of [3]. BH power has no reference line.\n")


def _drop_citation_run(paper: str, action: str, own: Any = None, by: str = "") -> cs.Result:
    sources = {"2": _src("2", "Two", FULL, full=True), "3": _src("3", "Three", FULL + "something else", full=True)}
    sources["3"].authors = [by] if by else []

    async def judge(prompt: str) -> str:
        rows = [ln.split(" | ") for ln in prompt.splitlines() if " | cites [" in ln]
        return json.dumps({"verdicts": [
            {"id": r[0], "supported": "[2]" in r[1] and "proof" in r[2], "quote": FULL[:40] if "proof" in r[2] else "",
             "why": "the sentence makes no claim taken from the source"} for r in rows]})

    async def repair(prompt: str) -> str:
        return json.dumps({"fixes": [{"id": i, "action": action} for i in json.loads(prompt)]})

    return _check(paper, sources, judge, repair, cs.new_record(paper, None), [], **({"own": own} if own else {}))


def test_a_sentence_that_cannot_stand_without_its_citation_is_not_left_cut_off() -> None:
    """Round s6 delivered 'We did not verify the equality itself against the text of.' (the source named by the citation
    was the object of the sentence)."""
    for action in ("drop_citation", "none"):
        out = _drop_citation_run(_DANGLING, action)
        assert "text of." not in out.paper and "against the text" not in out.paper, (action, out.paper)
        assert "BH power has no reference line." in out.paper and "[3]" not in out.paper


def test_a_cited_sentence_that_reads_whole_without_it_keeps_its_words() -> None:
    out = _drop_citation_run("BH power exceeds Bonferroni power in this run [3]. Next.\n", "drop_citation")
    assert out.paper.strip() == "BH power exceeds Bonferroni power in this run. Next."


def test_a_cut_off_sentence_inside_a_bullet_goes_but_a_bullet_that_is_only_it_stays_a_bullet() -> None:
    """The s6 sentence stood in a bullet, after two sentences of the same bullet."""
    inside = ("- The BH FDR reference is a bound. BH's proof of FDR control is in [2]. We did not verify the equality "
              "itself against the text of [3].\n- BH power has no reference line.\n")
    out = _drop_citation_run(inside, "drop_citation")
    assert "text of." not in out.paper and "- BH power has no reference line." in out.paper
    alone = "Intro [2].\n- We did not verify the equality itself against the text of [3].\n- Next point.\n"
    out2 = _drop_citation_run(alone, "drop_citation")
    assert "text of." not in out2.paper and "- Next point." in out2.paper and "\n- \n" not in out2.paper


def test_a_sentence_that_holds_a_result_and_ends_on_the_citations_words_stays_a_whole_sentence() -> None:
    """The citation was the object of the last words ('above the rounded 22 degrees of [3]') and the sentence holds a result
    of the study, so it cannot go whole: it used to stay as 'the rounded 22 degrees of.'"""
    paper = ("The proof of the error bound for independent trials is in [2]. "
             "The crossing is therefore somewhat above the rounded 22 degrees of [3]. Next point.\n")
    sources = {"2": _src("2", "Two", FULL, full=True), "3": _src("3", "Three", FULL + "something else", full=True)}

    async def judge(prompt: str) -> str:
        rows = [ln.split(" | ") for ln in prompt.splitlines() if " | cites [" in ln]
        return json.dumps({"verdicts": [{"id": r[0], "supported": "[2]" in r[1], "quote": FULL[:40] if "[2]" in r[1] else "",
                                         "why": "not shown"} for r in rows]})

    async def repair(prompt: str) -> str:
        return json.dumps({"fixes": [{"id": i, "action": "drop_citation"} for i in json.loads(prompt)]})

    out = _check(paper, sources, judge, repair, cs.new_record(paper, None), [], own=cs.OwnNumbers(["22"]))
    assert "the rounded 22 degrees." in out.paper and "degrees of." not in out.paper and "[3]" not in out.paper
    assert cs.uncut("Result is.") == "" and cs.uncut("It reads whole.") == "It reads whole."


# --- FI's own source lists are never prose -----------------------------------------------------------------------------

WEB_ONLY = """# Title

## Introduction
A claim from a page [W1]. Another one [W2].

## Further reading

- [W1] (2001). First page title. https://example.org/a
- [W2] Second page title. https://example.org/b
"""


def test_a_further_reading_list_without_references_is_not_read_as_sentences() -> None:
    sites = cs.find_sites(WEB_ONLY)
    assert [s.labels for s in sites] == [["W1"], ["W2"]]
    assert all(s.end <= cs.cited_text_end(WEB_ONLY) for s in sites)


def test_a_check_that_drops_every_citation_leaves_the_list_labels() -> None:
    sources = {"W1": _src("W1", "First page title", ""), "W2": _src("W2", "Second page title", "")}

    async def never(_prompt: str) -> str:
        return "{}"

    res = asyncio.run(cs.check_paper(
        WEB_ONLY, sources, own_numbers=set(), quote_ok=lambda q, t: False, judge=never, repair=never, record={},
        save=lambda r: None, judge_prompt=lambda c, s: "x", repair_prompt=lambda t: "x"))
    assert res.changed, "the body citations were dropped"
    assert res.paper.partition("## Further reading")[2] == WEB_ONLY.partition("## Further reading")[2]
    assert "- [W1] (2001). First page title." in res.paper


def test_a_paper_with_both_lists_has_the_same_sites_as_before() -> None:
    both = PAPER + "\n## Further reading\n\n- [W1] A page. https://example.org\n"
    assert [s.labels for s in cs.find_sites(both)] == [["1", "3"], ["2", "3", "4", "W2"], ["5"], ["6"]]
    assert cs.cited_text_end(both) == cs.references_start(both)


_PROOF = "The proof of the bound for independent inputs is in [2]. "


def test_a_citation_that_is_the_object_of_a_word_mid_sentence_does_not_leave_the_word_hanging() -> None:
    """Delivered papers read 'a series of follows', 'not a contradiction of, because', 'the statements in and with ...':
    the dropped citation was the object of the word before it, and only a sentence ENDING on such a word was mended."""
    for action in ("drop_citation", "none"):
        for sentence, broken in (
                ("The leading series of [3] follows the curve at small values.", "series of follows"),
                ("This is not a contradiction of [3], because its data differ from ours.", "contradiction of,"),
                ("This agrees with the statements in [3] and with the proof in [2].", "statements in and")):
            out = _drop_citation_run(_PROOF + sentence + " Next point.\n", action)
            assert broken not in out.paper and "[3]" not in out.paper, (action, sentence, out.paper)
            assert "Next point." in out.paper


def test_a_mid_sentence_object_citation_in_a_sentence_with_a_result_stays_and_says_so() -> None:
    paper = _PROOF + "The yield is 22 grams, above the value of [3], so it is larger. Next point.\n"
    out = _drop_citation_run(paper, "drop_citation", own=cs.OwnNumbers(["22"]))
    assert "22 grams" in out.paper and "[3]" not in out.paper
    row = next(r for r in out.rows if r.label == "3")
    assert "earlier work" in row.note
    assert "above the value of earlier work, so it is larger" in out.paper


def test_a_sentence_that_names_its_own_two_does_not_point_back_at_the_one_before() -> None:
    """A delivered paper read "Neither [10] nor varies the form": its sentence was about a source that does not show it and
    was to go, but the next one, "Neither [9] nor [11] mixes forms", was taken to refer back to it."""
    paper = _PROOF + "Neither [2] nor [3] varies the form. Neither [2] nor a later proof mixes forms. Next point.\n"
    out = _drop_citation_run(paper, "drop_citation")
    assert "nor varies" not in out.paper and "varies the form" not in out.paper
    assert "Neither [2] nor a later proof mixes forms. Next point." in out.paper


def test_a_sentence_about_two_sources_goes_whole_though_it_types_a_setting_of_the_study() -> None:
    """A delivered paper read "Neither nor earlier work reports a comparison ... at a fixed opening of 2.5": the setting
    typed in it was taken for a result of the study, so the sentence stayed, without its two sources."""
    said = "Neither [2] nor [3] compares five shapes at a fixed opening of 2.5."
    own = cs.OwnNumbers(["2.5", "22"])
    filled = _PROOF + "We find <!-- fi:v {{v:t}} -->22<!-- /fi:v --> grams. " + said + " Next point.\n"
    out = _drop_citation_run(filled, "drop_citation", own=own)
    assert "five shapes" not in out.paper and "grams. Next point." in out.paper
    typed = _drop_citation_run(_PROOF + "We find 22 grams. " + said + " Next point.\n", "drop_citation", own=own)
    assert "five shapes at a fixed opening of 2.5" in typed.paper  # there a typed number may be a result


def test_a_sentence_goes_though_the_one_that_refers_back_to_it_cites_when_that_one_goes_too() -> None:
    """A delivered paper read "None of earlier work reports a bracket ...": the next sentence, "None of them ... neither [5]
    nor [6] ...", kept it in the paper and was then taken out itself."""
    paper = _PROOF + ("We find <!-- fi:v {{v:t}} -->22<!-- /fi:v --> grams. None of [3] reports a limit for five shapes. "
                      "None of them varies the opening, and none of [3] searches it. Next point.\n")
    out = _drop_citation_run(paper, "drop_citation")
    assert "earlier work" not in out.paper and "grams. Next point." in out.paper
    kept = _drop_citation_run(paper.replace("none of [3] searches it", "[2] has the proof"), "drop_citation")
    assert "None of them varies the opening, and [2] has the proof." in kept.paper and "five shapes" in kept.paper


def test_what_goes_with_a_dropped_sentence_is_gone_for_the_one_before_too() -> None:
    """The follower a later sentence took with it is not read again as the follower of an earlier one, and a cut inside a
    longer cut takes nothing more."""
    start = _PROOF + "None of [3] reports a bound. None of [3] agrees. "
    out = _drop_citation_run(start + "This is expected. Next point. Last point.\n", "drop_citation")
    assert out.paper.rstrip().endswith("Next point. Last point.") and "None of" not in out.paper and "expected" not in out.paper
    held = _drop_citation_run(start + "This is expected. This 22 gram yield holds. Last point.\n", "drop_citation")
    assert "reports a bound. This 22 gram yield holds. Last point." in held.paper and "agrees" not in held.paper
    a, b = "One is so. ", "Two is so. "
    assert cs._apply(a + b + "Both hold. Next.", [(0, 32, ""), (11, 21, "")]) == "Next."


def test_words_given_to_an_author_go_with_the_author_s_work() -> None:
    """A delivered paper read "Rao and co-workers report that ..." with no number after it and no such work in its list."""
    for by, said in (("Mina Rao et al.", "Rao and co-workers report that round pans brown best [3]."),
                     ("Rao, Mina", "Round pans brown best, as Rao et al. report [3]."),
                     ("Mina Rao", "Rao makes the same argument for round pans [3].")):
        out = _drop_citation_run(_PROOF + said + " Next point.\n", "drop_citation", by=by)
        assert "Rao" not in out.paper and "Next point." in out.paper, out.paper
        assert "no longer cites" in next(r for r in out.rows if r.label == "3").note
    # A surname that is a word of the source names no one.
    assert "Else pans were used." in _drop_citation_run(_PROOF + "Else pans were used [3]. Next.\n", "drop_citation",
                                         by="Ann Else").paper
    # No person speaks in "Rao's number"; and a sentence that still cites a work of the author keeps its words.
    for said in ("Rao's number sets how a round pan browns [3].", "Rao shows the proof for round pans [2, 3]."):
        assert "Rao" in _drop_citation_run(_PROOF + said + " Next point.\n", "drop_citation", by="Mina Rao").paper
    # A result of the study in the sentence is never cut out.
    kept = _drop_citation_run(_PROOF + "Rao reports the 22 grams we find [3]. Next point.\n", "drop_citation",
                              own=cs.OwnNumbers(["22"]), by="Mina Rao")
    assert "22 grams" in kept.paper


def test_a_sentence_that_only_joins_two_things_said_of_the_one_before_still_points_back() -> None:
    paper = "The rule is in [3]. Both were run and gave the same. Next.\n"
    site = cs.find_sites(paper)[0]
    assert cs.referrer_end(paper, site)[0] > site.end
    own = paper.replace("Both were run and gave the same", "None of [2] or [3] mixes forms")
    assert cs.referrer_end(own, cs.find_sites(own)[0]) == (site.end, "")


def test_a_sentence_about_a_source_it_no_longer_cites_goes() -> None:
    """A delivered paper read "...the mechanism.  does not quantify ...": the citation was the sentence's subject."""
    out = _drop_citation_run(_PROOF + "Together they cover it. [3] does not weigh the loaves. Next point.\n", "drop_citation")
    assert "Together they cover it. Next point." in out.paper
    kept = _drop_citation_run(_PROOF + "Together they cover it. [3] does not reach the 22 grams we find. Next point.\n",
                              "drop_citation", own=cs.OwnNumbers(["22"]))
    assert "cover it. Earlier work does not reach the 22 grams we find. Next point." in kept.paper


def test_a_hanging_word_is_given_something_to_stand_on() -> None:
    assert cs.standing_in("A rounding of the model of [3], with load 0.3.", {"3"}) == "A rounding of the model of earlier work, with load 0.3."
    assert cs.standing_in("[2] and [3] show it.", {"3"}) == "[2] show it."
    assert cs.standing_in("[3] does not show it.", {"3"}) == "Earlier work does not show it."
    # a paper read "Neither earlier work nor earlier work reports a search"
    assert cs.standing_in("Neither [2] nor [3] reports a search.", {"2", "3"}) == "Neither of two earlier works reports a search."
    assert cs.standing_in("It agrees with both [2] and [3] here.", {"2", "3"}) == "It agrees with two earlier works here."
    assert cs.standing_in("Shown by neither [2] nor [3].", {"2", "3"}) == "Shown by neither of two earlier works."
    assert cs.standing_in("[3] (Rao, 2020) does not show it.", {"3"}) == "Earlier work does not show it."
    assert cs.standing_in("**[3]** does not show it.", {"3"}) == "**Earlier work** does not show it."
    assert cs.standing_in("[2] and [3] left it open at 22 grams [4].", {"2", "3"}) == "Earlier work left it open at 22 grams [4]."
    assert not cs.object_dropped("[3] The next sentence stands.", {"3"}) and cs._subject("[2] and [3] show it.", {"3"}) is None
    assert cs.standing_in("None of [3], [2] or [5] shows it.", {"3"}) == "None of [2] or [5] shows it."
    assert cs.standing_in("The relations of [2, 3] hold [3].", {"3"}) == "The relations of [2] hold."


def test_a_citation_after_a_complete_clause_keeps_its_sentence() -> None:
    out = _drop_citation_run(_PROOF + "The result holds [3]. Next point.\n", "drop_citation")
    assert "The result holds. Next point." in out.paper
    out2 = _drop_citation_run(_PROOF + "The result holds as shown [3], and the rest follows. Next.\n", "drop_citation")
    assert "The result holds as shown, and the rest follows." in out2.paper


@pytest.mark.parametrize("sentence, gone, left", [
    ("Neither [1] nor [8] varies the gain.", {"1"}, "Neither earlier work nor [8] varies the gain."),
    ("Neither [1] nor [8] varies the gain.", {"8"}, "Neither [1] nor earlier work varies the gain."),
])
def test_a_pair_that_loses_one_of_its_sources_is_not_left_open(sentence: str, gone: set[str], left: str) -> None:
    """The paper printed "Neither nor [8] varies ...": the first source of the pair went and its words stayed."""
    assert cs.object_dropped(sentence, gone) and cs.standing_in(sentence, gone) == left
    out = _drop_citation_run(_PROOF + "Neither [3] nor [2] weighs the loaves. Next point.\n", "drop_citation")
    assert "Neither" not in out.paper and "Next point." in out.paper
    assert cs.object_dropped("Both [1] and [8] report it.", {"1"})
    assert not cs.object_dropped("The gain holds for both [1], and it is small.", {"1"})


def test_object_dropped_reads_the_word_before_a_bracket_that_goes_whole() -> None:
    assert cs.object_dropped("A contradiction of [3], because x.", {"3"})
    assert not cs.object_dropped("A contradiction of [3], because x.", {"4"})
    assert not cs.object_dropped("A contradiction of [3, 4], because x.", {"3"})
    assert not cs.object_dropped("The result holds [3].", {"3"})


# --- a citation is read against its own part of the sentence ---------------------------------------------------------

_SNIPPET = ("Queue Waits in Small Shops | Request PDF  A survey of shop counters. Waits grow quickly with the arrival "
            "rate of customers, which ...")
_NO_RESULTS = cs.OwnNumbers()


def _snippet() -> cs.Source:
    src = _src("1", "Queue Waits in Small Shops", _SNIPPET)
    assert src.kind() == "snippet or contents list"
    return src


def _full(label: str, text: str) -> cs.Source:
    return _src(label, "Batching", FULL + text, full=True)


def _site(sentence: str) -> cs.Site:
    return cs.Site(0, len(sentence), sentence, cs.labels_in_text(sentence), "prose")


TWO_PARTS = ("Waits grow with the arrival rate [1], and batching orders lowers staffing cost considerably overall "
             "by 37% [2].")


def test_each_source_is_read_against_the_part_of_the_sentence_its_bracket_closes() -> None:
    site = _site(TWO_PARTS)
    src2 = _full("2", "batching orders lowers staffing cost considerably overall by 37%")
    # the words and the number of the second part are [2]'s claim, not [1]'s
    assert cs.pre_problem(site, "1", _snippet(), _NO_RESULTS) == ""
    assert cs.pre_problem(site, "2", src2, _NO_RESULTS) == ""
    # read against the whole sentence, as before, [1] is refused for them
    assert "37" in cs.pre_problem(site, "1", _snippet(), _NO_RESULTS, whole_sentence=True)
    # a number planted in a part is still read against the source that closes it, and only that source
    planted = _site("Waits grow with the arrival rate by 0.81 [1], and batching orders lowers staffing cost "
                    "considerably overall by 37% [2].")
    assert "0.81" in cs.pre_problem(planted, "1", _snippet(), _NO_RESULTS)
    assert cs.pre_problem(planted, "2", src2, _NO_RESULTS) == ""
    planted2 = _site("Waits grow with the arrival rate [1], and batching orders lowers staffing cost by 0.81 [2].")
    assert cs.pre_problem(planted2, "1", _snippet(), _NO_RESULTS) == ""
    assert "0.81" in cs.pre_problem(planted2, "2", src2, _NO_RESULTS)
    # a finding planted in the snippet source's own part is still refused
    finding = _site("Staffing models fail badly whenever weekend demand doubles sharply [1], and batching helps [2].")
    assert "only a snippet" in cs.pre_problem(finding, "1", _snippet(), _NO_RESULTS)


def test_a_bracket_in_a_list_of_citations_shares_the_claim_before_it_and_the_tail_goes_to_every_source() -> None:
    src2 = _snippet()
    src2.label = "2"
    src2.text = "Unrelated Title | Request PDF  Something else entirely about a different matter, which ..."
    src2.title = "Unrelated Title"
    # ", [2]" names no claim of its own: the claim before it is read against [2] too
    listed = _site("Waits grow with the arrival rate across busy counters [1], [2].")
    assert "says more than it shows" in cs.pre_problem(listed, "2", src2, _NO_RESULTS)
    # a claim written after the last bracket is read against each source
    tail = _site("Earlier work [1], [2] showed staffing models fail badly whenever weekend demand doubles sharply.")
    assert "only a snippet" in cs.pre_problem(tail, "1", _snippet(), _NO_RESULTS)
    # a label cited in two brackets is read against both of its parts
    twice = _site("Waits grow with the arrival rate [1], and staffing models fail badly whenever weekend demand "
                  "doubles sharply [1, 3].")
    assert "only a snippet" in cs.pre_problem(twice, "1", _snippet(), _NO_RESULTS)


def test_a_bracket_that_is_not_a_citation_does_not_split_the_sentence() -> None:
    for sentence in (
            "Batching lowers staffing cost within load share [0, 1] for shops [1].",
            "Batching lowers staffing cost within load share $x_{[2]}$ for shops [1].",
            "Batching lowers staffing cost within load share [2](http://x.org) for shops [1].",
            "Batching lowers staffing cost within load share [1995] for shops [1]."):
        site = _site(sentence)
        assert cs.pre_problem(site, "1", _snippet(), _NO_RESULTS) == cs.pre_problem(
            site, "1", _snippet(), _NO_RESULTS, whole_sentence=True) != "", sentence


def test_a_sentence_with_one_bracket_is_read_exactly_as_before() -> None:
    src2 = _full("2", "a passage with 12.5 in it")
    for sentence in ("Waits grow with the arrival rate [1].",
                     "Staffing models fail badly whenever weekend demand doubles sharply [1].",
                     "Earlier work [1] showed staffing models fail badly whenever weekend demand doubles sharply.",
                     "It rose by 12.5 and then by 44 overall [1, 2]."):
        site = _site(sentence)
        for lb, src in (("1", _snippet()), ("2", src2)):
            assert cs.pre_problem(site, lb, src, _NO_RESULTS) == cs.pre_problem(
                site, lb, src, _NO_RESULTS, whole_sentence=True), (sentence, lb)


def test_a_reword_that_keeps_each_source_on_its_own_part_can_stand() -> None:
    sources = {"1": _snippet(), "2": _full("2", "batching orders lowers staffing cost considerably overall by 37%")}
    site = _site(TWO_PARTS)
    fix = {"action": "reword", "source": "1", "quote": "Waits grow quickly with the arrival rate",
           "text": "Waits grow quickly with the arrival rate [1], and batching orders lowers staffing cost "
                   "considerably overall by 37% [2]."}
    plan = cs._validate_fix(site, {"labels": ["1"], "kept": ["2"]}, fix, sources, _NO_RESULTS, lambda q, t: q in t)
    assert plan and plan["action"] == "reword"


def _two_part_check(judge) -> cs.Result:
    paper = "# Title\n\n" + TWO_PARTS + " Next point.\n\n## References\n"
    sources = {"1": _snippet(), "2": _full("2", "batching orders lowers staffing cost considerably overall by 37%")}

    async def repair(prompt: str) -> str:
        return "{}"

    return _check(paper, sources, judge, repair, cs.new_record(paper, None), [])


def test_a_freed_citation_goes_to_the_reader_and_stays_when_it_names_a_passage() -> None:
    asked: list[str] = []

    async def judge(prompt: str) -> str:
        asked.append(prompt)
        quotes = {"1": "Waits grow quickly with the arrival rate", "2": "batching orders lowers staffing cost"}
        return json.dumps({"verdicts": [{"id": line.split(" | ")[0], "supported": True,
                                         "quote": quotes[line.split(" | ")[0][-1]]} for line in prompt.splitlines()]})

    out = _two_part_check(judge)
    assert any(":1 |" in p for p in asked), "the freed pair was asked"
    assert "[1]" in out.paper and "[2]" in out.paper
    assert {r.label: r.status for r in out.rows} == {"1": "supported", "2": "supported"}


def test_a_freed_citation_the_reader_does_not_answer_is_settled_by_the_whole_sentence() -> None:
    async def answers_only_two(prompt: str) -> str:
        return json.dumps({"verdicts": [{"id": line.split(" | ")[0], "supported": True,
                                         "quote": "batching orders lowers staffing cost"}
                                        for line in prompt.splitlines() if line.split(" | ")[0].endswith(":2")]})

    async def down(prompt: str) -> str:
        raise RuntimeError("down")

    for judge in (answers_only_two, down):
        out = _two_part_check(judge)
        rows = {r.label: r for r in out.rows}
        assert rows["1"].status in ("citation_dropped", "sentence_dropped") and "37" in rows["1"].problem, judge.__name__
        assert "[1]" not in out.paper
    # a pair the whole-sentence rule also passes is left unchecked, as before
    assert {r.label: r.status for r in _two_part_check(down).rows}["2"] == "unchecked"


def test_a_supplied_source_is_whole_only_within_its_limit_and_a_found_source_never() -> None:
    text = "A made-up survey of garden ponds and the weirs that empty them. " * 20
    assert cs.Source("1", "Ponds", text, whole_limit=len(text)).whole()
    assert not cs.Source("1", "Ponds", text, whole_limit=len(text) - 1).whole()
    assert not cs.Source("1", "Ponds", text).whole()  # a source FI found keeps its excerpt
    assert not cs.Source("1", "Ponds", "  ", whole_limit=100).whole()


def test_a_work_fi_knows_through_another_source_is_shown_as_what_that_source_says_of_it() -> None:
    text = ("Two outlets drain in step\n\nFI has not read this work. It is listed in the references of \"A tank note\". "
            "The sentences that cite it there:\n- Hill and Moore (1990) proved that two outlets keep the level under "
            "independent valves. (\"A tank note\")")
    src = cs.Source(label="4", title="Two outlets drain in step", text=text, second_hand=True)
    assert src.kind() == "what another source says of it"
    said = cs.find_sites("Two outlets keep the level under independent valves [4].")[0]
    assert cs.pre_problem(said, "4", src, cs.OwnNumbers()) == "", "the reader judges it on those sentences"
    number = cs.find_sites("Two outlets keep the level within 0.37 metres [4].")[0]
    assert "0.37" in cs.pre_problem(number, "4", src, cs.OwnNumbers()), "a number those sentences do not give is still refused"
    prompt = (Path(__file__).parents[1] / "agents" / "citation_check.md").read_text(encoding="utf-8")
    assert "`what another source says of it`" in prompt


def test_a_sentence_that_names_its_source_before_the_bracket_is_one_sentence():
    text = "Ruiz et al. [4] measured the drift of the clock. See Fig. 3 for ours, e.g. [2] for theirs."
    assert [(s.text, s.labels) for s in cs.find_sites(text)] == [
        ("Ruiz et al. [4] measured the drift of the clock.", ["4"]),
        ("See Fig. 3 for ours, e.g. [2] for theirs.", ["2"])]
    # the stop of "et al." still ends a sentence when a new one starts after it
    assert [text[a:b] for text in ["It was measured by Ruiz et al. We repeat it."]
            for a, b, _block in cs._pp.sentence_units(text)] == ["It was measured by Ruiz et al.", "We repeat it."]


#: A sentence as the paper holds it when it is checked: FI's value with its key, a count of trials and an interval inside.
_FILLED = ("At 12 posts the queue clears after <!-- fi:v {{v:clear_time:mean_ci @ posts=12, rate=45}} -->7.90 (95% CI 7.86 to "
           "7.93; 250 of 300 trials gave a value)<!-- /fi:v --> minutes, near the bound of 8.12 in [3].")


def test_the_numbers_inside_a_value_fi_filled_are_never_asked_of_the_source() -> None:
    src = _src("3", "Queues", "The bound at 12 posts is 8.12 minutes for every rate.", full=True)
    site = cs.find_sites(_FILLED + "\n")[0]
    assert cs._numbers("At <!-- fi:v {{v:x @ rate=45}} -->7.90<!-- /fi:v --> [3].") == ["7.90"], "the key is not prose"
    assert cs.pre_problem(site, "3", src, cs.OwnNumbers(["7.9"])) == ""
    out = _drop_citation_run(_FILLED.replace("8.12 in [3]", "9.47 in [3]") + "\n", "none")
    assert "9.47" in out.rows[0].problem and "250" not in out.rows[0].problem, "a number the writer typed is still asked for"


def test_the_same_number_typed_beside_the_value_is_still_asked_of_its_source() -> None:
    src = _src("3", "Queues", "The bound at 12 posts is 8.12 minutes for every rate.", full=True)
    own = cs.OwnNumbers(["7.9"])
    typed = _FILLED.replace("in [3].", "and a sample of 250 in [3].")
    site = cs.find_sites(typed + "\n")[0]
    assert "250" in cs.pre_problem(site, "3", src, own) and "250" in cs.pre_problem(site, "3", src, cs.own_here(own, site.text))
    assert "250" in cs.own_here(own, _FILLED) and "250" not in cs.own_here(own, "It serves 250 people [3].")


def test_an_aside_that_only_led_to_the_citation_goes_with_it() -> None:
    own = cs.OwnNumbers(["22"])
    said = "The queue clears after 22 minutes for one door (quoted from [3])"
    middle = _drop_citation_run(_PROOF + said + ", and sooner for two. Next point.\n", "drop_citation", own=own)
    assert "for one door, and sooner for two." in middle.paper and "quoted from" not in middle.paper
    end = _drop_citation_run(_PROOF + said + ". Next point.\n", "drop_citation", own=own)
    assert "The queue clears after 22 minutes for one door. Next point." in end.paper
    # only the parenthesis that held the citation, and never one that states a number
    assert cs.without_cut_aside("Two doors (and so on), as shown (quoted from [3]).", {"3"}) == "Two doors (and so on), as shown."
    assert cs.without_cut_aside("One door (at 12 of [3]) and (as others found [3]).", {"3"}) == (
        "One door (at 12 of [3]) and (as others found [3]).")
    assert cs.without_cut_aside("One door (see [3]).", {"3"}) == "One door."
    assert cs.without_cut_aside("One door (quoted from [4]).", {"3"}) == "One door (quoted from [4])."


def test_a_rewording_may_take_out_a_typed_number_the_study_shares_but_no_value_fi_filled() -> None:
    """Refused before: the study also runs at 38, so taking the unsupported "38 in water [2]" out of a sentence about
    sources counted as changing a result, and the false half stayed."""
    src = _src("3", "Queues", "Values near 0.17 are possible in principle, at 24 doors.", full=True)
    own = cs.OwnNumbers(["38", "7.9", "24", "12"])

    def judged(old: str, new: str, filled: bool = True, quote: str = ""):
        site = cs.Site(0, 0, old, ["3"], "prose")
        return cs._judge_fix(site, {"labels": [], "kept": ["3"]}, {"action": "reword", "source": "", "quote": quote, "text": new},
                             {"3": src}, cs.own_here(own, old), lambda *_: True, filled=filled)

    old, new = "Early work reached 38 posts and argued that 0.17 is possible [3].", "Early work argued that 0.17 is possible [3]."
    assert judged(old, new)[0]["text"] == new
    assert "changes a result" in judged(old, new, filled=False)[1], "a paper whose writer types the results keeps the old rule"
    value = "<!-- fi:v {{v:t}} -->7.9<!-- /fi:v -->"
    assert "changes a result" in judged(f"We find {value}, near 0.17 [3].", "It is near 0.17 [3].")[1]
    assert judged(f"We find {value} at 38 posts, near 0.17 [3].", f"We find {value}, near 0.17 [3].")[0]
    # a number of the study the sentence did not have is taken only when the retrieved text of a source it cites says it
    assert "changes a result" in judged(old, "Early work argued that 0.17 is possible at 12 doors [3].")[1]
    assert judged(old, "Early work argued that 0.17 is possible at 24 doors [3].", quote="possible in principle, at 24 doors")[0]
    assert judged(old, "Early work argued that 0.17 is possible at 24 doors [3].")[0], "the text says it, whatever passage was named"
    assert "changes a result" in judged(old, "Early work argued that 0.17 is possible at 24 doors.")[1], "no source is cited for it"


def test_a_sentence_put_right_to_what_its_own_source_says_is_not_refused() -> None:
    """Refused before, so only the citation went and the wrong statement stayed: the fix cited the sentence's own source
    without naming it again, and the right number was one the study runs at too."""
    src = _src("2", "Queues", "With side doors the wait per guest fell to 35.")
    own = cs.OwnNumbers(["35", "30"])
    site = cs.Site(0, 0, "Rao [2] describes how the wait fell to 30 with side doors.", ["2"], "prose")
    new = "Rao [2] describes how the wait fell to 35 with side doors."
    target = {"labels": ["2"], "kept": []}

    def judged(text: str):
        return cs._judge_fix(site, target, {"action": "reword", "source": "", "quote": "", "text": text}, {"2": src, "4": src},
                             own, lambda *_: True, filled=True)

    assert judged(new) == ({"action": "reword", "text": new, "source": ""}, "")
    assert "a source it may not" in judged(new.replace("[2]", "[4]"))[1]


def test_a_plan_number_is_turned_into_the_papers_number_of_the_same_source() -> None:
    listed = [{"label": "12", "title": "Widgets from Plastic: effects on hardness", "doi": ""},
              {"label": "3", "title": "Another work", "doi": "10.1/abc"}, {"label": "9", "title": "Not cited work", "doi": ""}]
    paper = [("1", "A first work", ""), ("2", "Other", "10.1/ABC"), ("4", "widgets from plastic effects on hardness", ""),
             ("5", "Not cited work", "")]
    numbers = cs.plan_source_numbers(listed, paper, cited=4)
    assert numbers == {"12": "4", "3": "2", "9": ""}, "by title or DOI; a source the References do not list has no number"
    text = "comparison with [12]; with [3, 12] and [9]; x[12]; [0, 1]; `[12]`; [2, 3]; [12](link)"
    assert cs.plan_text_to_paper(text, numbers) == (
        "comparison with [4]; with [2, 4] and; x[12]; [0, 1]; `[12]`; [2, 3]; [12](link)")
    assert cs.plan_text_to_paper("a [12][3] b x[3][12]", numbers) == "a [4][2] b x[3][12]", "a bracket after a source's own is one too"
    assert cs.plan_text_to_paper(text, {}) == text, "an older quest, with no record, is left as it was"


def test_a_work_held_by_its_library_record_is_read_for_the_credit_and_refused_for_a_number() -> None:
    text = ("A rule of thumb for outlets\n\nFI has not read this work and holds only its library record: Bo Moore, Cy Reed. "
            "A rule of thumb for outlets. Tank Letters, 1987.")
    src = cs.Source(label="4", title="A rule of thumb for outlets", text=text, authors=["Bo Moore", "Cy Reed"], record_only=True)
    assert src.kind() == "library record only"
    credit = cs.find_sites("The outlet rule used by most later designers and textbooks was introduced by Moore and Reed in 1987 [4].")[0]
    assert cs.pre_problem(credit, "4", src, cs.OwnNumbers()) == "", "the reader judges the credit, not a count of words"
    title_only = cs.Source(label="4", title=src.title, text=src.title, authors=src.authors)
    assert "says more than it shows" in cs.pre_problem(credit, "4", title_only, cs.OwnNumbers())
    number = cs.find_sites("Moore and Reed found that the rule holds within 12% [4].")[0]
    assert "12" in cs.pre_problem(number, "4", src, cs.OwnNumbers())
    for name, mark in (("citation_check_record", "`library record only`"), ("write", "`[not read]`"), ("write_patch", "`[not read]`")):
        assert mark in (Path(__file__).parents[1] / "agents" / f"{name}.md").read_text(encoding="utf-8"), name


# --- a passage across the end of a line, and a mark the PDF had no letter for ---------------------------------------


def test_a_passage_with_a_dash_at_the_end_of_a_line_is_found_and_its_words_are_never_run_together() -> None:
    from core.engine_base import _quote_in_source

    source = "Most of the sand–\nclay layers stay whole after the rain, over 10–\n20 m of depth, in a cross-\nbedded slope."
    for quote in ("Most of the sand–clay layers stay whole", "Most of the sand-clay layers stay whole",
                  "Most of the sand– clay layers stay whole", "over 10–20 m of depth", "in a cross-bedded slope"):
        assert _quote_in_source(quote, source), quote
    for quote in ("Most of the sandclay layers stay whole", "Most of the sand clay layers stay whole",
                  "Most of the sand–silt layers stay whole", "over 1020 m of depth, in"):
        assert not _quote_in_source(quote, source), quote


def test_what_a_prompt_shows_of_a_source_is_what_a_passage_is_looked_up_in() -> None:
    """A PDF left a control character where it had no letter for a minus. A reader shown it copies "mm1", which no lookup
    finds; shown the text as the lookup reads it, its copy is found."""
    from core.engine_base import _format_lit_excerpt, _quote_in_source

    raw = "The known factor is k = 7.3 mm\x021 and the crust is thin."
    shown = _format_lit_excerpt(raw, "A film")
    assert shown == "The known factor is k = 7.3 mm 1 and the crust is thin." == _src("1", "A film", raw).text
    assert _quote_in_source("k = 7.3 mm 1 and the crust", raw) and not _quote_in_source("k = 7.3 mm1 and the crust", raw)


def test_the_numbers_of_a_source_hold_no_reference_and_no_name_and_those_after_a_sign_set_as_a_letter() -> None:
    sign = "Only B16% of it dried, then B25 %. "
    for text in ("a loss of ~3.4 grains", "(3.4)", "it is 3.4.", "12,345 or 3.4, each", sign + "a loss of B3.4 grains"):
        assert "3.4" in cs.source_numbers(text), text
    # a part of another number; a name; a letter that one percentage, or a web address, does not show to be a sign
    for text in ("13.45", "3.45", "1.3.4", "34", "PM3.4 dust", "a loss of B3.4 grains", "about B16% in batch B3.4",
                 "at q=C3%BCr and q=C4%BCr, in batch C3.4", sign + "a loss of D3.4 grains", sign + "in AB3.4"):
        assert "3.4" not in cs.source_numbers(text), text
    assert cs.source_numbers("as other bakers report [12], of batch B12, in 1,200 runs") == {"1200"}
