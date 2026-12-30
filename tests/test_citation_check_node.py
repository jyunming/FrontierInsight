"""The citation check as a node of the graph (core/citation_support.py, ``Engine._node_citation_check``): it runs last, on
the paper that is delivered, with the reader's replies scripted. Every model call is counted on disk before it is made."""
from __future__ import annotations

import ast
import asyncio
import json
import re
from pathlib import Path

import pytest
import yaml
from langgraph.graph import END

from core import citation_support as cs
from core import receipts as _receipts
from core.config import (
    Config, EngineConfig, ExecutionConfig, KnowledgeConfig, OutputConfig, ProviderConfig,
)
from core.engine import Engine, _finalize_after_citation_edits

FIXTURE = Path(__file__).parent / "fixtures" / "replay" / "citations_unsupported"
REWEIGHTED = ("we use an iteratively reweighted least squares (IRLS) algorithm to obtain the maximum likelihood "
              "estimates of the model parameters and the error variances specific for the different species in a model")
ARUNTHONG = ("It is because the linearization and the inverse transformation to the original space in the linear least "
             "square method that give rise to the uncertainty.")


def _engine(tmp_path: Path) -> Engine:
    eng = Engine(Config(
        topic="t", title="t", provider=ProviderConfig(name="openai"),
        engine=EngineConfig(max_iterations=2, review_loop=False),
        execution=ExecutionConfig(sandbox="venv", timeout_s=60),
        knowledge=KnowledgeConfig(enabled=False),
        output=OutputConfig(output_dir=tmp_path / "out"),
    ))
    eng.config.pauses.review = "off"  # type: ignore[assignment]
    eng.quest_root = tmp_path  # type: ignore[attr-defined]
    eng.fi_dir = tmp_path / ".fi"  # type: ignore[attr-defined]
    return eng


def _literature() -> list[dict]:
    out = []
    for f in sorted((FIXTURE / "sources").glob("*.md")):
        _, front, body = f.read_text(encoding="utf-8").split("---", 2)
        meta = yaml.safe_load(front)
        meta["authors"] = ast.literal_eval(meta["authors"]) if isinstance(meta.get("authors"), str) else meta.get("authors")
        out.append({"content": body.strip(), "metadata": meta})
    return out


def _paper(tmp_path: Path) -> Path:
    path = tmp_path / "paper" / "paper.md"
    path.parent.mkdir(parents=True)
    # The replayed paper is from before FI's blocks left the paper: as FI leaves a paper now, without them (the checks
    # take them out before they read it).
    from core.disclosure import without_block

    path.write_text(without_block((FIXTURE / "paper.md").read_text(encoding="utf-8")), encoding="utf-8")
    return path


class Replies:
    def __init__(self, *, fix: bool = True, fail_judge: bool = False) -> None:
        self.calls: list[str] = []
        self.fix = fix
        self.fail_judge = fail_judge
        self.on_disk_at_call: list[int] = []
        self.fi_dir: Path | None = None

    async def __call__(self, prompt: str, *, node: str = "") -> str:
        if "**Citation Reader**" in prompt:
            self.calls.append(node)
            if self.fi_dir is not None:
                rec = json.loads((self.fi_dir / cs.FILE).read_text(encoding="utf-8"))
                self.on_disk_at_call.append(rec["judge_calls"] + rec.get("verify_calls", 0))
            if self.fail_judge:
                raise RuntimeError("UNAVAILABLE (code 503): No capacity available")
            verdicts = []
            for pid, label, sentence in re.findall(r"^(\S+) \| cites \[(\w+)\] \| (.*)$", prompt, re.M):
                if ">" in pid:
                    verdicts.append({"id": pid, "supported": True, "quote": REWEIGHTED if label == "5" else ARUNTHONG})
                elif label == "3" and "bias issues" not in sentence:
                    verdicts.append({"id": pid, "supported": True, "quote": ARUNTHONG})
                else:
                    verdicts.append({"id": pid, "supported": False, "quote": "", "why": "nothing in the retrieved text"})
            return json.dumps({"verdicts": verdicts})
        if "**Citation Fixer**" in prompt:
            self.calls.append(node)
            fixes = []
            for item in re.findall(r"^Item (\S+) \(", prompt, re.M):
                block = prompt.split(f"Item {item} (", 1)[1].split("\nItem ", 1)[0]
                if "regressed against" in block and self.fix:
                    fixes.append({"id": item, "action": "cite_other", "source": "5", "quote": REWEIGHTED})
                elif "bias issues" in block and self.fix:
                    fixes.append({"id": item, "action": "reword", "source": "3", "quote": ARUNTHONG,
                                  "text": "A linearised fit can carry the uncertainty of the transformation into the estimate [3]."})
            return json.dumps({"fixes": fixes})
        if "Claim Grounding" in prompt:
            self.calls.append("claim_check")
            return json.dumps({"claims": [{"claim": "the study ran 1200 trials", "basis": "experiment", "evidence": "protocol"}]})
        raise AssertionError(f"unexpected prompt for node {node}")


def _run(eng: Engine, paper: Path, replies: Replies, **state):
    eng._chat = replies  # type: ignore[assignment,method-assign]
    replies.fi_dir = eng.fi_dir
    base = {"topic": "t", "paper_md": str(paper), "literature": _literature(),
            "review": {"verdict": "accept", "must_flag_hits": []}, "iteration": 2, **state}
    return base, asyncio.run(eng._node_citation_check(base))  # type: ignore[arg-type]


def test_the_review_leaves_through_the_citation_check_and_it_leaves_for_the_end_or_a_person(tmp_path: Path) -> None:
    g = _engine(tmp_path)._build_graph()
    review = next(iter(g.branches["review"].values()))
    assert review.ends["done"] == "citation_check" and review.ends["human_feedback"] == "citation_check"
    after = next(iter(g.branches["citation_check"].values()))
    assert after.ends == {"done": END, "human_feedback": "human_feedback"}


def test_the_last_node_fixes_the_paper_numbers_the_sources_again_and_leaves_receipts_for_the_final_text(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    paper = _paper(tmp_path)
    replies = Replies()
    _state, out = _run(eng, paper, replies)
    final = paper.read_text(encoding="utf-8")
    assert out["citation_next"] == "done"
    # the sources the final text cites are 1 and 2 in the order it cites them; References lists exactly those
    refs = final.split("## References", 1)[1].split("## Further reading")[0]
    assert re.findall(r"^\d+\. ", refs, re.M) == ["1. ", "2. "]
    assert "Arunthong" in refs.split("\n2. ")[0] and "Gao" in refs.split("\n2. ")[1]
    assert "weighted linear regression [2]." in final
    assert "A linearised fit can carry the uncertainty of the transformation into the estimate [1]." in final
    assert [i["metadata"]["title"] for i in out["literature"][:2]] == [
        "Uncertainty analysis of linear least square fitting apply to non-linear model",
        "Improving uncertainty analysis in kinetic evaluations using iteratively reweighted least squares"]
    # the counts, the ledger, the receipts
    assert out["citation_check"]["found_unsupported"] == 4 and out["citation_check"]["supported"] == 1
    ledger = json.loads((paper.parent / "citations.json").read_text(encoding="utf-8"))
    assert len(ledger["citations"]) == 7 and (paper.parent / "CITATIONS.md").is_file()
    for check in ("citation_check", "claim_check"):
        _status, record, problem = _receipts.read(tmp_path, check)
        assert not problem and record["input_hashes"]["paper"] == _receipts.sha256(paper.read_bytes()), check
    assert _receipts.read(tmp_path, "citation_check")[0] == "pass"
    # one reading, one fix, one look at the fix (and the claim check on the paper as delivered)
    assert [c for c in replies.calls if c != "claim_check"] == ["oracle_review.citations", "write.citations", "oracle_review.citations"]
    assert replies.on_disk_at_call == [1, 2], "each call is counted on disk before it is made"


def test_a_second_pass_over_the_paper_it_left_asks_nothing(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    paper = _paper(tmp_path)
    _state, out = _run(eng, paper, Replies())
    again = Replies()
    _state, out2 = _run(eng, paper, again, literature=out["literature"])
    assert again.calls == [] and out2["citation_check"]["found_unsupported"] == 4


def test_a_reader_that_cannot_be_had_leaves_the_unread_citations_alone_and_stops_nothing(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    paper = _paper(tmp_path)
    before = paper.read_text(encoding="utf-8")
    replies = Replies(fail_judge=True)
    _state, out = _run(eng, paper, replies)
    final = paper.read_text(encoding="utf-8")
    assert out["citation_check"]["judge_failed"] and out["citation_check"]["unchecked"] == 2
    # [3] was not read, so it stays (it is the only source left, so it is numbered [1] now); the three the rules refuse
    # go, with no model, and References lists only the one that is left
    body, refs = final.split("## References", 1)
    assert body.count("[1]") == before.split("## References")[0].count("[3]") == 2
    assert "[2]" not in body and "[3]" not in body and "[4]" not in body
    assert len(re.findall(r"^\d+\. ", refs.split("## Further reading")[0], re.M)) == 1 and "Arunthong" in refs
    assert _receipts.read(tmp_path, "citation_check")[0] == "unknown"
    rec = json.loads((eng.fi_dir / cs.FILE).read_text(encoding="utf-8"))
    assert rec["judge_calls"] <= cs.MAX_JUDGE_CALLS and len([c for c in replies.calls if c != "claim_check"]) == rec["judge_calls"]


def test_the_calls_have_a_cap_and_a_resume_does_not_spend_them_again(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    paper = _paper(tmp_path)
    eng.fi_dir.mkdir(parents=True)
    eng._refresh_paper_facts({"paper_md": str(paper)})  # type: ignore[arg-type]  # FI's Limitations are in the paper first
    text = paper.read_text(encoding="utf-8")
    spent = cs.new_record(text, None)
    spent.update(judge_calls=cs.MAX_JUDGE_CALLS, repair_calls=cs.MAX_REPAIR_CALLS)
    (eng.fi_dir / cs.FILE).write_text(json.dumps(spent), encoding="utf-8")
    replies = Replies()
    _state, out = _run(eng, paper, replies)
    assert [c for c in replies.calls if c != "claim_check"] == [], "a paper whose calls were spent before the stop asks for no more"
    assert out["citation_check"]["unchecked"] == 2


def test_the_sources_are_numbered_again_in_the_order_the_text_cites_them() -> None:
    literature = _literature()
    paper = (FIXTURE / "paper.md").read_text(encoding="utf-8").replace("weighted linear regression [4]", "weighted linear regression [5]")
    text, ordered = _finalize_after_citation_edits(paper, literature, "external")
    body, refs = text.split("## References", 1)
    first_cited = [int(n) for n in dict.fromkeys(re.findall(r"\[(\d+)\]", body))]
    assert first_cited == sorted(first_cited) and first_cited[0] == 1
    assert text.endswith("\n") and "## Further reading" in text
    assert [i["metadata"]["title"] for i in ordered[:5]][0].startswith("Über die Reaktions")


def test_the_ledger_names_the_citations_by_the_numbers_of_the_paper_as_delivered(tmp_path: Path) -> None:
    """Round s6: the check judged the Holm sentence as [8]; the sources were then numbered again and the paper delivered
    it as [7], while the ledger (and the quality report built from it) still said [8] and listed [7] as another claim."""
    eng = _engine(tmp_path)
    paper = _paper(tmp_path)
    _run(eng, paper, Replies())
    final = paper.read_text(encoding="utf-8")
    body = final.split("## References", 1)[0]
    ledger = json.loads((paper.parent / "citations.json").read_text(encoding="utf-8"))
    kept = [r for r in ledger["citations"] if r["status"] == "supported"]
    assert kept
    for r in kept:
        assert r["sentence"] in body, "a backed citation is shown as the sentence stands in the delivered paper"
        assert f"[{r['label']}]" in r["sentence"] or r["label"] in re.findall(r"\[([^\]]+)\]", r["sentence"])
    for r in ledger["citations"]:
        if r["status"] != "supported":
            assert r["label"].startswith("was "), "a citation that was fixed is named as it was before the fix"
            if r.get("new_sentence"):
                assert r["new_sentence"] in body


class ShortFirst(Replies):
    """The reader's first reply backs [3] with a passage the source has but under the minimum length; asked again, it
    copies a longer one."""

    def __init__(self) -> None:
        super().__init__()
        self.reader_prompts: list[str] = []

    async def __call__(self, prompt: str, *, node: str = "") -> str:
        if "**Citation Reader**" in prompt:
            self.reader_prompts.append(prompt)
        reply = await super().__call__(prompt, node=node)
        if "**Citation Reader**" in prompt and len(self.reader_prompts) == 1:
            reply = reply.replace(json.dumps(ARUNTHONG), json.dumps("linearization"))
        return reply


def test_a_short_passage_the_source_has_is_asked_of_the_reader_once_more_with_a_note_not_sent_to_the_repair(tmp_path: Path) -> None:
    from core.engine_base import _QUOTE_MIN_CHARS

    eng = _engine(tmp_path)
    paper = _paper(tmp_path)
    replies = ShortFirst()
    _state, out = _run(eng, paper, replies)
    assert replies.calls[:3] == [eng._review_node("citation_check")] * 2 + ["write.citations"]
    second = replies.reader_prompts[1]
    asked = re.findall(r"^(\S+) \| cites \[(\w+)\] \| (.*)$", second, re.M)
    assert len(asked) == 1 and asked[0][1] == "3", "only the pair whose passage was short is asked again"
    assert asked[0][2].endswith(" | note: your earlier passage 'linearization' has 13 characters (counted with single "
                                "spaces, without the dots at its ends)")
    # the rule that says what the note means is in the second question only: the first reading is asked as before
    rule = (f"- A line may end with a note naming the passage you gave for it before: FI found that passage in the source, "
            f"but it is shorter than {_QUOTE_MIN_CHARS} characters. The note does not change how the line is judged; if "
            f"the line is supported, copy a longer passage (at least {_QUOTE_MIN_CHARS} characters) that states it.\n"
            f"- When unsure, answer `supported: false`.")
    assert rule in second
    assert "your earlier passage" not in replies.reader_prompts[0] and "A line may end with a note" not in replies.reader_prompts[0]
    assert "or answer supported: false" not in second
    # the same counts as the run whose reader gave the longer passage at once
    assert out["citation_check"]["found_unsupported"] == 4 and out["citation_check"]["supported"] == 1


# --- a re-ask for a passage too short shows the place that passage is in ------------------------------------------

HELD_LINE = ("In the second series the expansion of the measured level reads h(t) = h0 - kt + kq + o(q), with the correction "
             "set by the valve geometry, the gauge offset and the sampling interval.")
HELD = "kq + o(q)"  # in the source, under the minimum length: symbols, no number and no word the sentence has
NEAR = "Tanks drain with a constant that depends on the outlet and the fill level; the level falls each hour. "
OTHER = "The pump curve of the inlet and the pipe friction set how fast a reservoir refills between cycles. "
SHORT_TEXT = ("A made-up tank note.\n\n" + (OTHER * 12 + "\n\n") * 2 + (NEAR * 12 + "\n\n") * 2 + HELD_LINE + "\n\n"
              + (OTHER * 12 + "\n\n") * 2)
HELD_SENTENCE = "Tanks drain with a constant that depends on the outlet and the fill level, plus a term of order q [1]."
OTHER_SENTENCE = ("In the second series the expansion of the measured level has a correction set by the valve geometry, the "
                  "gauge offset and the sampling interval [1].")


def _reader_prompts(tmp_path: Path, **changes) -> list[str]:
    eng = _engine(tmp_path)
    paper = tmp_path / "paper" / "paper.md"
    paper.parent.mkdir(parents=True)
    paper.write_text(f"# A tank\n\n## Introduction\n\n{HELD_SENTENCE} {OTHER_SENTENCE}\n\n## References\n\n"
                     "1. Anon. A made-up tank note. 2020.\n", encoding="utf-8")
    prompts: list[str] = []

    async def chat(prompt: str, *, node: str = "") -> str:
        if "**Citation Reader**" not in prompt:
            return json.dumps({"fixes": [], "claims": []})
        prompts.append(prompt)
        lines = re.findall(r"^(\S+) \| cites \[1\] \| (.*)$", prompt, re.M)
        out = []
        for pid, sentence in lines:
            if sentence.startswith("Tanks") and len(prompts) == 1:
                out.append({"id": pid, "supported": True, "quote": HELD})
            else:
                out.append({"id": pid, "supported": True, "quote": HELD_LINE})
        return json.dumps({"verdicts": out})

    eng._chat = chat  # type: ignore[assignment,method-assign]
    literature = [{"content": SHORT_TEXT, "metadata": {
        "title": "A made-up tank note", "doi": "10.0000/tank.1", "authors": ["Anon"], "year": 2020,
        "source": "web", "full_text": True, **changes}}]
    state = {"topic": "t", "paper_md": str(paper), "literature": literature,
             "review": {"verdict": "accept", "must_flag_hits": []}, "iteration": 2}
    asyncio.run(eng._node_citation_check(state))  # type: ignore[arg-type]
    return prompts


@pytest.mark.parametrize("source, told", [("web", False), ("library_record", True), ("named_in_commission", True)])
def test_the_rule_for_a_work_fi_has_not_read_is_in_the_question_only_when_one_is_asked_about(
        tmp_path: Path, source: str, told: bool) -> None:
    # Held only by its record, the credit is judged by a rule of its own; every other study's reader is asked as before.
    prompts = _reader_prompts(tmp_path, source=source, full_text=source == "web")
    assert prompts and all(("marked `library record only`" in p) is told for p in prompts)
    assert not told or "(library record only)" in prompts[0] or "(what another source says of it)" in prompts[0]


def test_the_second_question_about_a_passage_too_short_shows_the_place_the_source_has_it(tmp_path: Path, monkeypatch) -> None:
    """The reader backed a sentence with a passage too short, taken from a stretch of the source that ANOTHER citing
    sentence brought into the first window. Asked again about that one sentence alone, the window still holds the
    stretch: FI's own lookup found the passage there, so FI shows it, instead of ranking the source on the sentence
    alone (which would leave it out, and the reader could not copy a longer passage of it)."""
    from core.engine import _format_lit_excerpt

    _CITATION_SOURCE_CHARS = 2500  # a share a sentence that leaves most of the made-up source out
    monkeypatch.setattr("core.engine_write._CITATION_SOURCE_CHARS", _CITATION_SOURCE_CHARS)
    assert len(SHORT_TEXT) > _CITATION_SOURCE_CHARS
    alone = _format_lit_excerpt(SHORT_TEXT, "A made-up tank note", query=HELD_SENTENCE, budget=_CITATION_SOURCE_CHARS)
    assert HELD_LINE not in alone, "the fixture: ranked on the re-asked sentence alone, the stretch is left out"
    prompts = _reader_prompts(tmp_path)
    assert len(prompts) == 2 and HELD_LINE in prompts[0]
    assert re.findall(r"^\S+ \| cites \[1\] \| Tanks drain", prompts[1], re.M), "the held pair is asked again"
    assert HELD_LINE in prompts[1], "the place FI found the short passage in is shown with the second question"


def test_every_sentence_that_cites_a_source_brings_its_own_share_of_the_source(tmp_path: Path) -> None:
    """Sentences that cite one source each get their own share of its text: with one share for all of them a passage
    that bears out one sentence is crowded out by the others, and its true citation is cut."""
    topics = ("inlet valve", "gauge drift", "outer wall", "night cooling", "float switch", "drain mesh")
    said = {t: f"The {t} was found to lose three parts of its strength each season in the long series of tanks." for t in topics}
    fill = "A plain remark on the {} and on the {} that says nothing of note for the reader of this report. "
    text = "A made-up tank note.\n\n" + "\n\n".join(
        (fill.format(t, t) * 14) + "\n\n" + said[t] + "\n\n" + (fill.format(t, t) * 14) for t in topics)
    eng = _engine(tmp_path)
    paper = tmp_path / "paper" / "paper.md"
    paper.parent.mkdir(parents=True)
    body = " ".join(f"The {t} loses three parts of its strength each season [1]." for t in topics)
    paper.write_text(f"# A tank\n\n## Introduction\n\n{body}\n\n## References\n\n1. Anon. A made-up tank note. 2020.\n",
                     encoding="utf-8")
    prompts: list[str] = []

    async def chat(messages, *a, **k):
        prompt = messages if isinstance(messages, str) else str(messages)
        prompts.append(prompt)
        ids = re.findall(r"^(\S+) \| cites \[1\] \| The ([a-z]+ [a-z]+)", prompt, re.M)
        return json.dumps({"verdicts": [{"id": i, "supported": True, "quote": said[t]} for i, t in ids]})

    eng._chat = chat  # type: ignore[assignment,method-assign]
    literature = [{"content": text, "metadata": {"title": "A made-up tank note", "doi": "10.0000/tank.1", "authors": ["Anon"],
                                                 "year": 2020, "source": "web", "full_text": True}}]
    state = {"topic": "t", "paper_md": str(paper), "literature": literature,
             "review": {"verdict": "accept", "must_flag_hits": []}, "iteration": 2}
    asyncio.run(eng._node_citation_check(state))  # type: ignore[arg-type]
    assert [t for t in topics if said[t] not in " ".join(prompts[0].split())] == []
