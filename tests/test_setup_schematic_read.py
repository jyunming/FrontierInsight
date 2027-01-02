"""The reading of a drawing before it may be shown (``core/setup_schematic_read.py``, ``core/setup_schematic_list.py``) and the
text it is read against (``core/setup_schematic_facts.py``).

No model is called: the answers are written here. The drawing is the stored one of a small made-up scene (a cart with three
crates and a pull to the right): ``tests/fixtures/drawing/cart_*``."""
from __future__ import annotations

import asyncio
import copy
import json
import shutil
import string
from pathlib import Path
from typing import Any

import pytest

from core import frozen_protocol
from core import setup_schematic_list as L
from core import setup_schematic_note as N
from core import setup_schematic_read as Q
from core.drawing import words as W
from core.provider import ImageInputUnsupported, ProviderLimitError
from core.setup_schematic_facts import facts_text

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "drawing"
FACTS = (FIXTURE / "cart_study.txt").read_text(encoding="utf-8")
WORDS = {"cart": "A cart carries three crates", "crate": "A cart carries three crates", "F": "A pull F acts on the cart to the right"}
PROMPTS = {n: string.Template((ROOT / "agents" / f"{n}.md").read_text(encoding="utf-8")) for n in (q.prompt for q in Q.QUESTIONS)}

#: What a model answers when it is asked for the build note of the cart, and the note FI takes from it.
NOTE_SAID = {
    "ways": [{"about": "F", "says": "F pulls the cart forward.", "from": "calculated", "calc": "F = 12 N > 0"}],
    "things": [{"about": "cart", "says": "A flat bed on wheels; the crates stand on it.", "from": "field"},
               {"about": "crate", "says": "A box with six flat faces.", "from": "field"}],
    "marks": [{"about": "F", "says": "F acts at the front edge of the bed.", "from": "text"}],
    "names": [{"about": "load", "says": "The load is a weight and no body of its own.", "from": "field"}], "conflicts": []}
NOTE = N.judge(json.dumps(NOTE_SAID), FACTS)["note"]


@pytest.fixture
def picture(tmp_path: Path) -> dict[str, Any]:
    """The stored drawing as the loop hands it over. The colours are not stored: every thing is grey here."""
    import numpy as np
    from PIL import Image

    shutil.copy(FIXTURE / "cart.npz", tmp_path / "cart.npz")
    rec = json.loads((FIXTURE / "cart_scene.json").read_text(encoding="utf-8"))
    rec["index"] = str(tmp_path / "cart")
    high, wide = np.load(tmp_path / "cart.npz")["top"].shape
    Image.fromarray(np.full((high, wide, 3), 200, np.uint8)).save(tmp_path / "cart.png")
    return dict(png=tmp_path / "cart.png", facts=FACTS, rec=rec, words=WORDS, note=NOTE, lined=True)


def _letters(v: dict[str, Any], tmp_path: Path) -> str:
    return Q.with_lines(v["png"], "", tmp_path / "letters.png")


class Reader:
    """Answers the questions as a careful reader of a good drawing does, except for what ``change`` alters, by question; the
    values of ``change`` are functions of the good answer, one per time the question is asked (the last one stays)."""

    def __init__(self, v: dict[str, Any], tmp_path: Path, **change: Any) -> None:
        self.letters, self.change, self.asked = _letters(v, tmp_path), change, []
        self.pictures: list[bool] = []

    def good(self, name: str, prompt: str) -> dict[str, Any]:
        if name == "call1":
            lines: dict[str, Any] = {}
            for line in prompt.splitlines():
                number, dot, text = line.partition(". ")
                if dot and number.rstrip("*").isdigit() and ("cart" in text or "crate" in text):
                    lie = "to the left" in text
                    lines[number.rstrip("*")] = {"seen": "no" if lie else "yes", "why": "", "against": "none",
                                                 **({"words": "none" if lie else "A cart carries three crates"} if "*" in number else {})}
            return {"strip": self.letters, "lines": lines, "other": [], "differs": "yes", "hard": []}
        if name == "call2":
            return {"bodies": {"1": {"role": "named", "words": "A cart"}, "2": {"role": "named", "words": "three crates"}},
                    "arrows": {"1": {"fits": "yes", "words": "A pull F acts on the cart", "acts_on": "cart", "changes": "none"}}, "ranges": {}}
        if name == "call3":
            return {"strip": self.letters, "places": [{"words": "to the right", "picture": "The arrow points right.", "agrees": "yes"}]}
        if name == "call4":                                  # every line of the note, then every mark, in the order of the prompt
            note, marks = (prompt.split(head)[1].split("\n# ")[0] for head in ("\n# The note\n", "\n# The marks in the picture\n"))
            return {"strip": self.letters, "scenes": [{"at": "a", "shows": "One pull to the right.", "case": "the only one", "agrees": "yes"}],
                    "note": {n: {"shows": "It is so.", "agrees": "yes"} for n in self.numbers(note)},
                    "marks": {n: {"measures": "F", "stands": "cart", "agrees": "yes"} for n in self.numbers(marks)}, "names": [], "other": [], "open": {}}
        points = prompt.split("\n# The points\n")[1].split("\n# ")[0]
        return {"strip": self.letters, "points": {n: {"shows": "It is so.", "remains": "none", "sort": "not so"} for n in self.numbers(points)}}

    @staticmethod
    def numbers(lines: str) -> list[str]:
        return [line.split(". ")[0] for line in lines.splitlines() if line.split(". ")[0].isdigit()]

    async def __call__(self, prompt: str, picture: bytes | None) -> str:
        kind = next(q.name for q in Q.QUESTIONS if prompt.startswith(PROMPTS[q.prompt].template.split("$")[0]))
        self.asked.append(kind)
        self.pictures.append(picture is not None)
        answer, changes = self.good(kind, prompt), self.change.get(kind) or []
        if changes:
            answer = changes[min(self.asked.count(kind), len(changes)) - 1](answer)
        if isinstance(answer, BaseException):
            raise answer
        return answer if isinstance(answer, str) else "Here it is: " + json.dumps(answer)


def _read(v: dict[str, Any], folder: Path, ask: Any) -> dict[str, Any]:
    return asyncio.run(Q.read(v, folder, ask, PROMPTS))


def _keep(a: Any) -> Any:
    return a


def _wrong_letters(a: dict[str, Any]) -> dict[str, Any]:
    return a | {"strip": "AAAAA"}


def _line(text: str, **answer: str) -> Any:
    """Changes the answer to the line of the list that holds ``text``."""
    def change(a: dict[str, Any]) -> dict[str, Any]:
        a["lines"][NUMBER[text]] |= answer
        return a
    return change


#: The lines of the list for the cart, in FI's order; the untrue one is the arrow turned round.
LINES = ["cart, named 'cart' in the picture", "crate (3 times)", "crate rests on cart.", "An arrow 'F' acts on cart, to the right.",
         "An arrow 'F' acts on cart, to the left.", "The words 'cart' name cart", "The caption, printed under the picture later"]
NUMBER = {text: str(i) for i, text in enumerate(LINES, 1)}


# ------------------------------------------------------------------ what the reader is asked


def test_the_list_says_what_the_drawing_shows_with_one_untrue_line(picture, tmp_path):
    _, shown = Q._prepared(picture, tmp_path)
    numbered, facts, lines = shown.numbered, shown.known, Q.QUESTIONS[0].texts(shown)["list"]
    assert [text.startswith(start) for (_, _, text), start in zip(numbered, LINES)] == [True] * len(LINES)
    assert [sort for _, sort, _ in numbered] == ["seen", "seen", "rest", "said", "untrue", "seen", "page"]
    assert "5*. An arrow 'F' acts on cart, to the left." in lines   # marked as its true twin is: the reader cannot tell
    assert facts["arrows"] == ["An arrow 'F' acts on cart, to the right; it starts on cart and points out of cart."]
    assert [b.split(",")[0] for b in facts["bodies"]] == ["cart", "crate (3 of them)"]
    assert "carries crate" in facts["bodies"][0] and "rests on cart" in facts["bodies"][1]


def test_the_way_of_an_arrow_is_said_as_it_points_on_the_page():
    """An arrow along a slanted direction of the scene was named by a way it does not point on paper."""
    def arrow(x: float, y: float, way: Any = (1, 0, 0)) -> dict[str, Any]:
        return dict(kind="force", text="F", way=way, start_on="cart", end_on=None, off=0, free=None, start_mm=[10, 10], end_mm=[10 + x, 10 + y])
    assert L.page_way(arrow(10, 0)) == "to the right"
    assert L.page_way(arrow(0, -10)) == "downward"
    assert L.page_way(arrow(7, 7)) == "to the upper right"
    assert L.arrow_line([arrow(-7, -7)]) == "An arrow 'F' acts on cart, to the lower left."
    assert L.arrow_line([arrow(-7, -7)], turned=True) == "An arrow 'F' acts on cart, to the upper right."
    assert L.arrow_line([arrow(10, 0, "up")]) == "An arrow 'F' acts on cart, upward."   # the scene's own word wins
    row = [arrow(10, 0), arrow(-10, 0), arrow(0, 10)]
    assert L.arrow_line(row) == "Arrows 'F' start on cart, toward several sides."


def test_a_thing_shown_once_more_elsewhere_on_the_page_is_known_by_its_name():
    bead = {"name": "bead", "each": [{"frame": 0}]}
    spot = {"name": "enlarged bead", "each": [{"frame": 1}]}
    here = {"name": "small bead", "each": [{"frame": 0}]}
    G = [bead, spot, here]
    assert L.again_of(spot, G) == "bead"
    assert L.again_of(here, G) is None      # in the same scene: another thing
    assert L.again_of(bead, G) is None


# ------------------------------------------------------------------ verdicts


def test_the_one_untrue_line_is_untrue_and_says_something_else():
    """A turned line that only lacks its bracket says what a true line says already; what hangs on a thing may well be said to rest
    on it: a reader who accepts such a line has read well."""
    def thing(name: str, low: float, high: float, **more: Any) -> dict[str, Any]:
        return {"name": name, "count": 1, "kind": "body", "each": [{"box": [[0, 0, low], [10, 10, high]], "frame": 0}], **more}

    def rests(*pairs: str) -> list[tuple[str, str, Any]]:
        return [("rest", f"{p}.", None) for p in pairs]

    rec = {"objects": [thing("shelf", 20, 22), thing("book", 22, 30), thing("lamp", 12, 20), thing("desk", 0, 12)]}
    said = lambda lines, facts="A shelf.": (L.untrue(lines, facts, rec) or (None, None))[1]
    assert said(rests("book rests on shelf")) == "shelf rests on book."
    assert said(rests("lamp rests on shelf")) is None, "it hangs: the lower one is said to rest on the higher one"
    assert said(rests("book rests on shelf", "shelf rests on lamp", "lamp rests on desk")) == "lamp rests on book.", "best over one thing between"
    pull = dict(kind="force", text="F", way="right", start_on="shelf", end_on=None, off=0, free=None, start_mm=[0, 0], end_mm=[9, 0])
    push = pull | {"way": "left", "end_mm": [-9, 0]}
    arrow = lambda a: ("arrow", L.arrow_line([a]), [a])
    assert said([arrow(pull)]) == "An arrow 'F' acts on shelf, to the left."
    assert said([arrow(pull), arrow(push)]) is None, "each one turned is what the other one says"


def test_a_good_drawing_is_accepted_with_four_questions(picture, tmp_path):
    ask = Reader(picture, tmp_path)
    out = _read(picture, tmp_path / "read", ask)
    assert out["refused"] is False and out["faults"] == [] and out["void"] == []
    assert ask.asked == ["call1", "call2", "call3", "call4"]
    assert ask.pictures == [True, False, True, True]        # the list is read against the text without the picture
    assert json.loads((tmp_path / "read" / "gate.json").read_text(encoding="utf-8")) == out


@pytest.mark.parametrize("change, fault", [
    # a line FI made that the text does not say, and one it says otherwise
    ({"call1": [_line(LINES[3], words="none", why="Nothing is said of it.")]}, "The text does not say this."),
    ({"call1": [_line(LINES[3], words="a pull on the crates")]}, "not in the text: 'a pull on the crates'"),
    ({"call1": [_line(LINES[1], seen="no", why="There are two.")]}, "The picture does not show this: There are two."),
    ({"call1": [lambda a: a | {"differs": "no"}]}, "A reader cannot see what is compared or changed."),
    ({"call1": [lambda a: a | {"hard": ["F is too small."]}]}, "Hard to read: F is too small."),
    ({"call1": [lambda a: a | {"other": [{"what": "The cart has no crates.", "against": "carries three crates"}]}]}, "The cart has no crates."),
    ({"call2": [lambda a: a | {"arrows": {"1": {"fits": "no", "acts_on": "the crates", "words": "A pull F acts"}}}]}, "By the text it acts on the crates"),
    ({"call2": [lambda a: a | {"bodies": a["bodies"] | {"2": {"role": "extra", "words": "none", "why": "No crate."}}}]}, "the text names no such body"),
    ({"call3": [lambda a: a | {"places": [{"words": "to the right", "picture": "The arrow points left.", "agrees": "no"}]}]}, "The arrow points left. The text says: to the right"),
])
def test_what_speaks_against_the_drawing_refuses_it_and_is_named(picture, tmp_path, change, fault):
    out = _read(picture, tmp_path / "read", Reader(picture, tmp_path, **change))
    assert out["refused"] and any(fault in f for f in out["faults"]), out["faults"]


def test_an_objection_without_words_of_the_text_refuses_nothing(picture, tmp_path):
    change = {"call1": [lambda a: a | {"other": [{"what": "The cart looks heavy.", "against": "the cart is light"}]}],
              "call3": [lambda a: a | {"places": [{"words": "on its left side", "picture": "On the right.", "agrees": "no"}]}]}
    assert _read(picture, tmp_path / "read", Reader(picture, tmp_path, **change))["refused"] is False


def test_what_lies_on_what_is_refused_only_with_words_of_the_text_against_it(picture, tmp_path):
    """FI measured that the crates rest on the cart; a reader who sees it otherwise has found no fault unless the text does."""
    unseen = _read(picture, tmp_path / "a", Reader(picture, tmp_path, call1=[_line(LINES[2], seen="no", why="I see a gap.")]))
    assert unseen["refused"] is False
    against = {"call1": [_line(LINES[2], seen="yes", why="It is upside down.", against="A cart carries three crates")]}
    assert _read(picture, tmp_path / "b", Reader(picture, tmp_path, **against))["refused"] is True


def test_fi_own_checks_refuse_whatever_the_reader_says(picture, tmp_path):
    v = picture | {"facts": FACTS.replace("three", "four"), "words": {k: w.replace("three", "four") for k, w in WORDS.items()}}
    ask = Reader(v, tmp_path)
    ask.good = lambda name, prompt, good=ask.good: json.loads(json.dumps(good(name, prompt)).replace("three", "four"))
    out = _read(v, tmp_path / "read", ask)
    assert out["refused"] and out["faults"] == ["The text says 4 crate, the picture has 3."]


def _wrong(**parts: Any) -> Any:
    """Changes the specialist's answer: ``note`` and ``marks`` by number, the lists as they are."""
    def change(a: dict[str, Any]) -> dict[str, Any]:
        for k, v in parts.items():
            a[k] = a[k] | v if isinstance(v, dict) else v
        return a
    return change


def _sorted(*how: str) -> Any:
    return lambda a: a | {"points": {str(i): {"shows": "", "remains": "", "sort": q} for i, q in enumerate(how, 1)}}


NO = {"2": {"shows": "A closed box.", "agrees": "no", "what": "The cart is a closed box."}}


def test_what_the_specialist_calls_wrong_refuses_only_when_the_second_one_calls_it_false(picture, tmp_path):
    """The milder second answer: what only could be better is a wish, and what is mistaken counts for nothing."""
    said = {"call4": [_wrong(note=NO, other=[{"at": "crate", "what": "It has no lid."}], scenes=[{"at": "a", "shows": "Two pulls.", "case": "none", "agrees": "no", "what": ""}])]}
    points = ["The cart is a closed box. (The note: cart: A flat bed on wheels; the crates stand on it. [field])",
              "Panel a: Two pulls. This is no case of the study.", "'crate': It has no lid."]
    ask = Reader(picture, tmp_path, call5=[_sorted("false", "not so", "ideal")], **said)
    out = _read(picture, tmp_path / "a", ask)
    assert ask.asked == ["call1", "call2", "call3", "call4", "call5"] and ask.pictures[-2:] == [True, True]
    assert out["call4"]["no"] == points
    assert out["refused"] and out["faults"] == ["[specialist] " + points[0]] and out["wishes"] == [points[2]]
    mild = _read(picture, tmp_path / "b", Reader(picture, tmp_path, call5=[_sorted("ideal", "ideal", "not so")], **said))
    assert mild["refused"] is False and mild["faults"] == [] and mild["wishes"] == points[:2]


def test_a_mark_and_a_misleading_name_are_held_against_what_they_mean(picture, tmp_path):
    asked: list[str] = []
    ask = Reader(picture, tmp_path, call5=[_sorted("false", "false")],
                 call4=[_wrong(marks={"1": {"measures": "F", "stands": "crate", "agrees": "no", "what": "It pulls a crate."}},
                               names=[{"at": "F", "line": "5", "what": "It looks like a body."}, {"at": "cart", "line": "99", "what": "The note does not say so."}])])
    ask.good = lambda name, prompt, good=ask.good: asked.append(prompt) or good(name, prompt)
    out = _read(picture, tmp_path / "read", ask)
    assert out["faults"] == ["[specialist] It pulls a crate. (The mark: An arrow 'F' acts on cart, to the right.)", "[specialist] 'F': It looks like a body."]
    assert "# The marks in the picture\n1. An arrow 'F' acts on cart, to the right.\n2. A line leads from the words 'cart' to cart.\n" in asked[3]
    assert "1. F: F pulls the cart forward. [calculated: F = 12 N > 0]\n" in asked[3], "the calculation is for who can judge it"


def test_what_the_note_says_after_all_is_no_fault(picture, tmp_path):
    silent = {"call1": [_line(LINES[3], words="none", why="Nothing is said of its place.")]}
    asked: list[str] = []
    for words, refused in (("F acts at the front edge of the bed", False), ("F acts at the rear edge", True), ("none", True)):
        ask = Reader(picture, tmp_path, call4=[_wrong(open={"1": words})], **silent)
        ask.good = lambda name, prompt, good=ask.good: asked.append(prompt) or good(name, prompt)
        out = _read(picture, tmp_path / words, ask)
        assert out["refused"] is refused and len(out["dropped"]) == (not refused), words
    assert "# The open points\n1. \"An arrow 'F' acts on cart, to the right.\" The text does not say this." in asked[3]


@pytest.mark.parametrize("false", ["A pull F acts on the cart to the left", "A pull F acts on the cart to the right"])
def test_a_fault_stays_whatever_sentence_the_note_calls_false(picture, tmp_path, false):
    """It was dropped when it shared most of its words with such a sentence: "to the right" and "to the left" do, so a picture with
    the arrow the wrong way round passed."""
    against = {"call3": [lambda a: a | {"places": [{"words": "A pull F acts on the cart to the right", "picture": "F points left.", "agrees": "no"}]}]}
    note = NOTE | {"conflicts": [{"false": false, "right": "See the formula.", "why": "F > 0"}]}
    out = _read(picture | {"note": note}, tmp_path / "read", Reader(picture, tmp_path, **against))
    assert out["refused"] is True and out["dropped"] == []
    assert out["for_drawer"] == ["[places] F points left. The text says: A pull F acts on the cart to the right"]


def test_a_name_that_only_the_study_uses_stands_with_its_plain_words_or_not_at_all(picture, tmp_path):
    """Its own code for a case means nothing to a reader. FI sees it in the words of the picture, whatever the readers say."""
    note = NOTE | {"names": [{"about": "", "says": "It names how the crates stand.", "from": "text", "code": "case B", "instead": "crates stacked in one pile"}]}
    def own(words: str) -> list[str]:
        rec = json.loads(json.dumps(picture["rec"]))
        rec["words"][0]["text"] = words
        return Q.own_checks(rec, FACTS, WORDS, N.text(note))[0]
    assert own("case B") == ["'case B': 'case B' is a name that only this study uses, no reader knows it. Say what it is instead: crates stacked in one pile"]
    assert len(own("case B: crates in one pile")) == 1, "only some of its plain words"
    assert own("case B: crates stacked\nin one pile") == [] and own("crates stacked in one pile") == [] and own("showcase Bar") == []
    rec = copy.deepcopy(picture["rec"])
    rec["words"][0]["text"] = "case B"
    assert _read(picture | {"rec": rec, "note": note}, tmp_path / "read", Reader(picture, tmp_path))["refused"] is True


def test_a_curve_beside_axes_is_called_a_sketch():
    """It looks like a result, and FI did not calculate it."""
    line = lambda name, *p: {"name": name, "path": [list(q) for q in p]}
    axes = [line("force axis", (10, 10), (10, 40)), line("time axis", (10, 40), (50, 40))]
    curve = line("pull over time", (11, 39), (20, 30), (30, 24), (49, 20))
    word = lambda text, x=12.0: {"text": text, "box": [x, 5.0, x + 20, 8.0]}
    found = W.sketches({"lines": [*axes, curve], "words": [word("Pull over time")]})
    assert found == ["The curve 'pull over time' beside its axes looks like a result of the study. Say in its title that it is a sketch."]
    assert W.sketches({"lines": [*axes, curve], "words": [word("Sketch of the pull over time")]}) == []
    assert W.sketches({"lines": [*axes, curve], "words": [word("sketch", 120.0)]}) == found, "another panel's word"
    assert W.sketches({"lines": [curve], "words": []}) == [] and W.sketches({"lines": axes, "words": []}) == []
    one = line("both axes", (10, 10), (10, 40), (50, 40))
    assert W.sketches({"lines": [one, curve], "words": []}) == found


# ------------------------------------------------------------------ the build note


def test_the_note_is_numbered_lines_for_who_draws_and_who_reads():
    assert N.text(NOTE).splitlines()[:5] == [
        "## Where things go, and what happens at the numbers of the study", "1. F: F pulls the cart forward. [calculated: F = 12 N > 0]", "",
        "## How the things are built", "2. cart: A flat bed on wheels; the crates stand on it. [field]"]
    assert [i for i, _ in N.lines(NOTE)] == [1, 2, 3, 4, 5]
    note = NOTE | {"conflicts": [{"false": "three crates", "right": "There are two.", "why": "2 x 5 kg = 10 kg"}]}
    assert N.text(note).splitlines()[-1] == "6. The text says \"three crates\". This does not hold: There are two. [2 x 5 kg = 10 kg]"


def test_only_what_stands_in_the_text_is_a_name_of_the_study_or_a_contradiction():
    said = {**NOTE_SAID, "names": [{"code": "case B", "instead": "crates in a pile", "says": ""}, {"code": "case Q", "instead": "no crates", "says": "It is empty."},
                                   {"code": "B", "instead": "a pile", "says": "One letter is found everywhere."}],
            "conflicts": [{"false": "to the left", "right": "to the right", "why": ""}, {"false": "three crates", "right": "two", "why": ""}]}
    note = N.judge("Here: " + json.dumps(said), FACTS + " In case B the crates are in a pile.")["note"]
    assert [q.get("code") for q in note["names"]] == ["case B", None, None]
    assert [q["false"] for q in note["conflicts"]] == ["three crates"]


@pytest.mark.parametrize("answer", ["I cannot say.", json.dumps({**NOTE_SAID, "marks": None}), json.dumps({**NOTE_SAID, "ways": [], "things": []})])
def test_an_answer_that_is_no_note_is_none(answer):
    got = N.judge(answer, FACTS)
    assert got["void"] and got["note"] is None


def test_words_of_the_note_may_be_quoted_but_no_number_of_it():
    note = N.judge(json.dumps({**NOTE_SAID, "marks": [{"about": "bed", "says": "The bed is 40 cm above the floor.", "from": "calculated", "calc": "wheel 30 cm"}]}), FACTS)["note"]
    more = W.with_note(N.text(note))
    assert W.found("A flat bed on wheels", FACTS + more) and not W.found("A flat bed on wheels", FACTS)
    assert not W.found("40 cm above the floor", FACTS + more) and "40" not in more and "wheel 30" not in more and "How the things" not in more


def test_the_writer_of_the_note_gets_the_formulas_and_constants_of_the_plan_and_no_expected_result(tmp_path):
    root = _study(tmp_path)
    frozen = root / "needs" / "FROZEN_PROTOCOL.json"
    kept = json.loads(frozen.read_text(encoding="utf-8"))
    kept["protocol"] |= {"model": {"equations": [{"formula": "F = mu * m * g", "derivation": "friction of a rolling wheel"}]},
                         "hypothesis": "The pull doubles.", "definitions": {"pull": "the force at the rope"}}
    frozen.write_text(json.dumps(kept), encoding="utf-8")
    more = N.more(root)
    for said in ("- F = mu * m * g  (friction of a rolling wheel)", "wheel_mm = 120", "- load", "- The cart has four wheels.", "- pull: the force at the rope"):
        assert said in more
    assert "doubles" not in more and "Pull needed" not in more


# ------------------------------------------------------------------ answers that are no reading


@pytest.mark.parametrize("name, spoiled, why", [
    ("call1", lambda a: a["lines"][NUMBER[LINES[4]]].update(seen="yes", words="A pull F acts on the cart") or a, "the untrue line was accepted"),
    ("call1", lambda a: a["lines"][NUMBER[LINES[4]]].update(seen="yes", words="none") or a, "the untrue line was accepted"),
    ("call1", lambda a: a["lines"][NUMBER[LINES[4]]].update(seen="yes", words="no such words") or a, "the untrue line was accepted"),
    ("call1", _wrong_letters, "the letters under the picture are wrong"),
    ("call3", _wrong_letters, "the letters under the picture are wrong"),
    ("call4", _wrong_letters, "the letters under the picture are wrong"),
    ("call1", lambda a: a["lines"].pop("2") and a, "no answer for number 2"),
    ("call1", lambda a: {k: v for k, v in a.items() if k != "other"}, "no answer for other"),
    ("call4", lambda a: a["note"].pop("3") and a, "no answer for note 3"),
    ("call4", lambda a: a["marks"].pop("1") and a, "no answer for marks 1"),
    ("call4", lambda a: {k: v for k, v in a.items() if k != "scenes"}, "no answer for scenes"),
    ("call2", lambda a: a | {"bodies": {"1": {"role": "named"}}}, "no answer for bodies 2"),
    ("call2", lambda a: "I cannot say.", "the answer is no JSON object"),
    ("call1", lambda a: a | {"lines": list(a["lines"].values())}, "no answer for number 1"),
    ("call1", lambda a: a | {"hard": "none"}, "no answer for hard"),
    ("call2", lambda a: a | {"bodies": list(a["bodies"].values())}, "no answer for bodies 1"),
    ("call2", lambda a: a | {"arrows": list(a["arrows"].values())}, "no answer for arrows 1"),
    ("call3", lambda a: {"strip": a["strip"]}, "no answer for places"),
    ("call4", lambda a: a | {"names": 1}, "no answer for names"),
    ("call4", lambda a: a | {"other": True}, "no answer for other"),
])
def test_an_answer_that_is_no_reading_is_asked_for_once_more_and_twice_refuses(picture, tmp_path, name, spoiled, why):
    ask = Reader(picture, tmp_path, **{name: [spoiled, _keep]})
    out = _read(picture, tmp_path / "a", ask)
    assert out["refused"] is False and ask.asked.count(name) == 2
    assert len(out["void"]) == 1 and why in out["void"][0]
    ask = Reader(picture, tmp_path, **{name: [spoiled]})
    out = _read(picture, tmp_path / "b", ask)
    assert out["refused"] and ask.asked.count(name) == 2 and why in out["faults"][0]
    assert out["for_drawer"] == [], "no fault of the picture"


def test_a_sorting_that_leaves_a_point_out_is_asked_for_once_more(picture, tmp_path):
    ask = Reader(picture, tmp_path, call4=[_wrong(note=NO)], call5=[_sorted(), _sorted("maybe")])
    out = _read(picture, tmp_path / "read", ask)
    assert ask.asked.count("call5") == 2 and out["void"] == ["call5: no answer for number 1"] * 2 and out["refused"] and out["for_drawer"] == []


def test_a_failed_call_is_no_answer_and_no_refusal(picture, tmp_path):
    broken = lambda a: RuntimeError("the connection was closed")
    once = Reader(picture, tmp_path, call2=[broken, _keep])
    assert _read(picture, tmp_path / "a", once)["refused"] is False and once.asked.count("call2") == 2
    twice = Reader(picture, tmp_path, call2=[broken])
    with pytest.raises(Q.NoAnswer) as stop:
        _read(picture, tmp_path / "b", twice)
    assert stop.value.question == "call2" and twice.asked == ["call1", "call2", "call2"]
    assert not (tmp_path / "b" / "gate.json").exists()


@pytest.mark.parametrize("error", [ProviderLimitError("You've hit your usage limit, resets 3pm"), ImageInputUnsupported("no pictures")])
def test_a_failure_that_will_not_clear_is_not_tried_again(picture, tmp_path, error):
    ask = Reader(picture, tmp_path, call3=[lambda a: error])
    with pytest.raises(Q.NoAnswer) as stop:
        _read(picture, tmp_path / "read", ask)
    assert ask.asked == ["call1", "call2", "call3"] and stop.value.error is error


def test_a_further_question_and_a_further_text_need_no_change_of_the_reading(picture, tmp_path, monkeypatch):
    extra = Q.Question("call6", "note", "a_note", False, lambda a, s: dict(void=None, faults=[a] if a != "fine" else []))
    monkeypatch.setattr(Q, "QUESTIONS", (*Q.QUESTIONS, extra))
    monkeypatch.setitem(PROMPTS, "a_note", string.Template("Does it follow the order?\n$order\n$facts"))
    ask, seen = Reader(picture, tmp_path), []
    ask.good = lambda name, prompt, good=ask.good: (seen.append(prompt) or "It does not.") if name == "call6" else good(name, prompt)
    out = _read(picture | {"texts": {"order": "Crates stand in a row."}}, tmp_path / "read", ask)
    assert out["faults"] == ["[note] It does not."] and "Crates stand in a row.\n" + FACTS in seen[0]


def test_a_reading_stopped_in_the_middle_goes_on_with_the_next_question(picture, tmp_path):
    with pytest.raises(Q.NoAnswer):
        _read(picture, tmp_path / "read", Reader(picture, tmp_path, call3=[lambda a: ProviderLimitError("usage limit reached")]))
    ask = Reader(picture, tmp_path)
    assert _read(picture, tmp_path / "read", ask)["refused"] is False
    assert ask.asked == ["call3", "call4"]
    again = Reader(picture, tmp_path)
    _read(picture, tmp_path / "read", again)
    assert again.asked == []
    changed = Reader(picture, tmp_path)                      # another text: what was answered about the old one does not count
    _read(picture | {"facts": FACTS + " It is made of wood."}, tmp_path / "read", changed)
    assert changed.asked == ["call1", "call2", "call3", "call4"]


# ------------------------------------------------------------------ the text of the study

SIMPLE = {
    "grid": {"load_kg": [10, 20, 40], "surface": ["dry", "wet"], "step_ms": [1]},
    "constants": {"wheel_mm": 120, "tolerance": 0.01},
    "labels": {"load_kg": "Load on the cart (kg)", "surface": "Floor", "wheel_mm": "Wheel diameter (mm)", "step_ms": "Time step (ms)"},
    "numerical_settings": {"step_ms": 1},
    "metrics": [{"id": "pull_N", "label": "Pull needed", "role": "result"}],
    "system": {"parts": [{"id": "cart", "name": "Cart", "kind": "part", "carries": ["load_kg"]},
                         {"id": "floor", "name": "Floor", "kind": "part", "carries": ["surface"]}],
               "links": [{"from": "cart", "to": "floor", "what": "weight"}], "direction": {"what": "Gravity", "points": "down"}},
}
PLAN_MD = """# Plan

## The design (used as written)

```yaml
variables:
  independent: [load, floor]
  controls: [The cart has four wheels.]
method: >
  The cart stands on a level floor. A rope pulls the cart to the right. We run 30 seeds and fit a line with numpy.
  The pull is expected to grow with the load.
```
"""


def _study(tmp_path: Path) -> Path:
    root = tmp_path / "quest"
    root.mkdir()
    (root / "config.yaml").write_text("topic: |\n  TOPIC: How hard must one pull a loaded cart?\n  CONTEXT: The cart carries its load on a flat bed.\n", encoding="utf-8")
    (root / "plan.md").write_text(PLAN_MD, encoding="utf-8")
    frozen_protocol.freeze(root, copy.deepcopy(SIMPLE), approved_by="test", source="test")
    return root


def test_the_text_holds_what_the_thing_is_and_no_result_and_no_computing(tmp_path):
    text = facts_text(_study(tmp_path))
    assert "How hard must one pull a loaded cart?" in text
    assert "- Load on the cart (kg): 10, 20, 40\n" in text and "- Wheel diameter (mm): 120\n" in text
    for said in ("The cart carries its load on a flat bed.", "The cart stands on a level floor.", "A rope pulls the cart to the right."):
        assert said in text
    for left_out in ("seeds", "numpy", "expected", "Pull needed", "Time step", "tolerance"):
        assert left_out not in text


def test_a_setting_whose_values_are_names_is_shown_with_them_and_what_the_plan_says_of_them(tmp_path):
    """S3: "3 kinds" told a reader nothing. The names are written apart, the plan's own bracket stands behind them, and the plan's
    words on a name that the text does not explain come at the end."""
    plan = copy.deepcopy(SIMPLE)
    plan["grid"] |= {"drive": ["rope1", "rope2"], "tyre": ["none", "grooved"]}
    plan["labels"] |= {"drive": "Drive", "tyre": "Tyre"}
    root = tmp_path / "quest"
    root.mkdir()
    (root / "config.yaml").write_text("topic: How hard must one pull a loaded cart?\n", encoding="utf-8")
    (root / "plan.md").write_text(PLAN_MD.replace("[load, floor]", '["Drive (one rope in front / one rope at each side)", "Tyre (none, grooved)"]').replace(
        "We run 30 seeds", "Use these drives: (a) rope 1: one rope tied to the middle of the front edge; (b) rope 2 comes last. We run 30 seeds"), encoding="utf-8")
    frozen_protocol.freeze(root, plan, approved_by="test", source="test")
    text = facts_text(root)
    assert "- Drive: rope 1, rope 2 (one rope in front / one rope at each side)\n" in text
    assert "- Tyre: none, grooved\n" in text, "a bracket that says no more than the names is not repeated"
    assert text.rstrip().endswith("Rope 1: one rope tied to the middle of the front edge.")


def test_the_text_needs_only_the_frozen_plan(tmp_path):
    root = _study(tmp_path)
    (root / "config.yaml").unlink()
    (root / "plan.md").unlink()
    assert "Load on the cart" in facts_text(root)
    frozen_protocol.path(root).unlink() if hasattr(frozen_protocol, "path") else (root / "needs" / "FROZEN_PROTOCOL.json").unlink()
    with pytest.raises(Exception):
        facts_text(root)
