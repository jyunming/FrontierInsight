"""A formula the writer leaves open is closed by the writer before the paper goes out, and never takes the words after it
along (``generation.paper.formula_left_open``, ``Engine._repair_named_wording``, ``core/wording_repair.py``).

LaTeX stops on one open formula, and the reader then gets the whole paper as the browser prints it. The model is a fake here."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core import paper_scope as _paper_scope
from core import refuted_sentences as R
from core import wording_repair as W
from generation import paper as P
from tests.test_wording_repair import FIXED, GARBLED, IDENT, OTHER, PAPER, _run, _setup

OPEN = (r"The tank drains until $h_1 = 3/[5(2 - 0.40)] = 0.375. After that, the two $\pm u$ walls hold $|v| = 2$ back, "
        r"so no water leaves by them.")
CLOSED = OPEN.replace("0.375.", "0.375$.")
BROKEN = PAPER.replace("The lid slowed the cooling.", "The lid slowed the cooling.\n\n" + OPEN + "\n\n"
                       + "Each vessel stood on the same wooden table, away from the window and the door. " * 6)


# ---- what is a formula, and which one does not close ------------------------------------------------------------------

def test_an_open_formula_does_not_take_the_words_up_to_the_next_one() -> None:
    parts = list(P._split_math_segments(OPEN))
    assert [s for s, is_math in parts if is_math] == [r"$\pm u$", "$|v| = 2$"]
    assert r"$\pm u$" in P._tighten_inline_math(OPEN)


def test_a_formula_typed_with_a_space_before_its_closing_sign_is_still_one() -> None:
    text = r"the height $ h_1 $, the speed ($v$) and the width $w_1 $-- all in m"
    assert P._tighten_inline_math(text) == r"the height $h_1$, the speed ($v$) and the width $w_1$-- all in m"
    assert P.formula_left_open(text) == ""


@pytest.mark.parametrize("text, starts", [
    (OPEN, "$h_1 = 3/[5"),
    (CLOSED, ""),
    (r"a height $\hat{h$ here", r"$\hat{h$"),
    (r"a set $\{h\}$ of heights", ""),
    ("it costs $5 to fill and $12 to drain", ""),
    (r"a drift of $\pm$1 mm", ""),
    ("set `$HOME` first", ""),
    (r"a price in \$ per litre", ""),
    ("the speed $v = $2.50 m/s", "$v ="),
])
def test_the_open_formula_is_found_and_money_and_code_are_not(text: str, starts: str) -> None:
    found = P.formula_left_open(text)
    assert found.startswith(starts) and bool(found) == bool(starts)


# ---- what may differ in the repair ------------------------------------------------------------------------------------

@pytest.mark.parametrize("new, refused", [
    (CLOSED, ""),
    (OPEN, "it is the passage as it was"),
    (CLOSED.replace("two", "three"), "more than the signs"),
    (CLOSED.replace("0.375", "0.357"), "more than the signs"),
    (OPEN.replace("= 2$", "$ = 2"), "does not close"),
])
def test_only_the_signs_that_close_a_formula_may_change(new: str, refused: str) -> None:
    why = W.formula_problem(OPEN, new)
    assert (refused in why) if refused else why == ""


@pytest.mark.parametrize("old, new, taken", [
    (r"a share \frac{1}{20} of $h = 3 m", r"a share \frac{1}{20} of $h = 3$ m", True),
    (r"a share \frac{1}{20} of $h = 3 m", r"a share \frac{12}{0} of $h = 3$ m", False),
    ("rows 1 2 and $h = 3 m", "rows 12 and $h = 3$ m", False),
    ("two lids and $h = 3 m", "twolids and $h = 3$ m", False),
    ("$h = 3m and on", "$h = 3$m and on", True),
    ("a price in $ per litre", r"a price in \$ per litre", True),
])
def test_the_signs_never_make_other_numbers_or_words(old: str, new: str, taken: bool) -> None:
    assert (W.formula_problem(old, new) == "") is taken


@pytest.mark.parametrize("old, new, taken", [
    ("it cools as $a^{b+c} + d", "it cools as $a^{b+c} + d$", True),
    ("it cools as $a^{b+c} + d", "it cools as $a^b+c + d$", False),       # the pair no longer holds the sum
    ("it cools as $a^{b+c} + d", "it cools as $a^{b+c + d}$", False),
    (r"it cools as $\sqrt{x+y} + z", r"it cools as $\sqrt{x+y + z}$", False),
    ("it cools as $a^b+c in all", "it cools as $a^b$+c in all", True),
    ("it cools as $a^b+c in all", "it cools as $a^{b+c}$ in all", False),  # no brace was open
    (r"a height $z_{\text{lid$ and on", r"a height $z_{\text{lid}}$ and on", True),
    ("a height $a^b^c$ in m", "a height $a^{b^c}$ in m", True),           # closed, and LaTeX stops on it
])
def test_what_a_pair_of_braces_holds_stays_in_it(old: str, new: str, taken: bool) -> None:
    assert (W.formula_problem(old, new) == "") is taken


@pytest.mark.parametrize("old, new, taken", [
    ("The the cup cools by $a+b in all.", "The cup cools by $a+b$ in all.", True),
    ("The the cup cools by $a+b in all.", "The cup cools by $a-b$ in all.", False),
    ("The the cup cools by $a+b$ in all.", "The cup cools by $a-b$ in all.", False),
    (r"The the cup cools by $\alpha x$.", r"The cup cools by $\beta x$.", False),
    ("The the cup cools as $a^{b+c}$.", "The cup cools as $a^b+c$.", False),
    (r"It falls to $a/(1 - b) \cdot$ a smaller height.", "It falls to $a/(1 - b)$, a smaller height.", True),
    (r"Cup $x$ and and cup $y$ hold {{v:left @ cup=x}} $\times f$.", r"Cups $x$ and $y$ hold {{v:left @ cup=x}} $\times f$.", True),
])
def test_a_named_sentence_keeps_the_formulas_it_had(old: str, new: str, taken: bool) -> None:
    why = W.problem(old, new)
    assert why == ("" if taken else "it changes a formula of the sentence")


def test_no_corrected_sentence_may_leave_a_formula_open() -> None:
    whole, cut = "The height $h$ is 3 of the tea.", "The height $h is 3 of the tea."
    assert "does not close" in W.problem("The the height $h$ is 3 of the tea.", cut)
    assert "does not close" in R.replacement_problem(whole, cut, lambda _t: set())
    assert R.replacement_problem(whole, "The height $h$ is 3.", lambda _t: set()) == ""


# ---- the step before the paper goes out --------------------------------------------------------------------------------

def _no_latex(eng: Any, stop: dict[str, str] | None = None) -> list[Path]:
    tried: list[Path] = []

    async def latex(path: Path, _state: Any) -> dict[str, str]:
        tried.append(path)
        return stop or {}

    eng._latex_stop = latex
    return tried


def _formula_reply(text: str, ident: str = "formula 1") -> str:
    return json.dumps([{"id": ident, "replace": text}])


def test_the_writer_closes_the_formula_and_nothing_else_changes(tmp_path: Path) -> None:
    eng, path, _ident, state, calls = _setup(tmp_path, [_formula_reply(CLOSED)], paper=BROKEN, places=[])
    _no_latex(eng)
    _run(eng, state)
    assert [node for node, _prompt in calls] == ["write.wording"]
    assert "does not close: $h_1 = 3/[5" in calls[0][1] and calls[0][1].count("The tank drains until") == 1
    assert path.read_text(encoding="utf-8") == BROKEN.replace(OPEN, CLOSED)
    _run(eng, state)  # a second pass finds nothing to ask about
    assert len(calls) == 1


def test_a_reply_that_changes_the_words_is_refused(tmp_path: Path) -> None:
    eng, path, _ident, state, _calls = _setup(
        tmp_path, [_formula_reply(CLOSED.replace("no water", "all water"))], paper=BROKEN, places=[])
    _no_latex(eng)
    _run(eng, state)
    assert path.read_text(encoding="utf-8") == BROKEN


def test_a_sound_paper_asks_no_model(tmp_path: Path) -> None:
    eng, path, _ident, state, calls = _setup(tmp_path, [], paper=BROKEN.replace(OPEN, CLOSED), places=[])
    tried = _no_latex(eng)
    _run(eng, state)
    assert calls == [] and tried == [path]


def test_the_paragraph_latex_stops_on_goes_to_the_writer_with_its_message(tmp_path: Path) -> None:
    eng, path, _ident, state, calls = _setup(tmp_path, [_formula_reply(CLOSED)], paper=BROKEN.replace(OPEN, CLOSED), places=[])
    tex = r"The tank drains until \(h_1 = 0.375\). After that, the two \(\pm u\) walls hold \(|v| = 2\) back, so no water leaves by them."
    _no_latex(eng, {"error": "Extra }, or forgotten $.", "paragraph": tex})
    _run(eng, state)
    assert "LaTeX stops on a formula in it: Extra }, or forgotten $." in calls[0][1]
    assert path.read_text(encoding="utf-8") == BROKEN.replace(OPEN, CLOSED)  # the reply changed nothing


def test_a_stop_in_a_text_of_fis_own_asks_no_model(tmp_path: Path) -> None:
    eng, _path, _ident, state, calls = _setup(tmp_path, [], paper=BROKEN.replace(OPEN, CLOSED), places=[])
    _no_latex(eng, {"error": "Dimension too large.", "paragraph": r"\caption{Every vessel over the whole hour of pouring.}"})
    _run(eng, state)
    assert calls == []


def test_a_named_sentence_and_an_open_formula_share_one_call(tmp_path: Path) -> None:
    ident = next(k for k, p in _paper_scope.mark(BROKEN)[1].items() if p.passage.strip() == GARBLED)
    replies = json.dumps([{"id": ident, "replace": FIXED}, {"id": "formula 2", "replace": CLOSED}])
    eng, path, _ident, state, calls = _setup(tmp_path, [replies], paper=BROKEN)
    _no_latex(eng)
    _run(eng, state)
    assert len(calls) == 1
    assert path.read_text(encoding="utf-8") == BROKEN.replace(GARBLED, FIXED).replace(OPEN, CLOSED)


def test_a_formula_in_a_sentence_the_review_named_is_one_repair(tmp_path: Path) -> None:
    broken = GARBLED.replace("or 5", "or $t = 5")
    eng, _path, _ident, state, calls = _setup(tmp_path, ["[]"], paper=PAPER, places=[])
    _path.write_text(PAPER.replace(GARBLED, broken), encoding="utf-8")
    state["review"]["wording_places"] = [{"id": IDENT, "passage": broken, "fault": "words doubled"}]
    _no_latex(eng)
    _run(eng, state)
    assert "words doubled; a formula in it does not close" in calls[0][1] and "### formula" not in calls[0][1]


def test_a_repair_of_both_may_not_change_the_formula(tmp_path: Path) -> None:
    broken = GARBLED.replace("the glass (small", "the glass, $t + u (small")
    paper = PAPER.replace(GARBLED, broken)
    for sign, taken in (("+", True), ("-", False)):
        fixed = FIXED.replace("the glass", f"the glass, $t {sign} u$")
        eng, path, _ident, state, _calls = _setup(tmp_path / str(taken), [_formula_reply(fixed, IDENT)], paper=PAPER, places=[])
        path.write_text(paper, encoding="utf-8")
        state["review"]["wording_places"] = [{"id": IDENT, "passage": broken, "fault": "words doubled"}]
        _no_latex(eng)
        _run(eng, state)
        assert path.read_text(encoding="utf-8") == (paper.replace(broken, fixed) if taken else paper)


# ---- where LaTeX stopped -------------------------------------------------------------------------------------------------

def test_the_paragraph_latex_names_is_read_from_the_source_it_read(tmp_path: Path) -> None:
    gen, asked = P.PaperGenerator.__new__(P.PaperGenerator), []

    def pandoc(cmd: list[str], out_dir: Path, _timeout: int) -> SimpleNamespace:
        asked.append(cmd)
        Path(cmd[-1]).write_text("intro\n\nThe tank \\(h\nstays full.\n\nThe end.\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stderr="")

    gen._run_pandoc = pandoc  # type: ignore[method-assign]
    pdf = tmp_path / "paper.pdf"
    cmd = ["pandoc", "paper.md", "-o", str(pdf)]
    got = gen._what_stopped_it(cmd, tmp_path, pdf, "Error producing PDF.\n! Missing $ inserted.\n<inserted text>\nl.5 \n")
    assert got == {"error": "Missing $ inserted.", "paragraph": "The tank \\(h\nstays full."}
    assert asked[0][-1].endswith(".tex") and not list(tmp_path.glob("*.tex"))
    assert gen._what_stopped_it(cmd, tmp_path, pdf, "pandoc: no such file") == {} and len(asked) == 1


def test_the_paragraph_of_the_paper_is_known_by_its_words() -> None:
    places = W.paragraphs(BROKEN, len(BROKEN))
    at = W.paragraph_of(BROKEN, places, OPEN.replace("$", r"\("))
    assert at is not None and BROKEN[at[0]:at[1]] == OPEN
    assert W.paragraph_of(BROKEN, places, "A caption of other words about the vessels") is None
    under = next(BROKEN[a:b] for a, b in places if OTHER in BROKEN[a:b])  # directly under its heading, no blank line
    assert under.startswith(OTHER) and "#" not in under
