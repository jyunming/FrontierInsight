"""A deck and a poster print what was written: a sign stays a sign, a star stays a star, a long title leaves the brand mark
free, and no words of FI's own instructions or planning stand on them."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from generation import poster as poster_mod
from generation import slides as slides_mod
from generation._pptx_slides import render_marp_to_pptx
from generation.slides import _stars_as_meant

ROOT = Path(__file__).resolve().parent.parent

STAR_BREAKS_BOLD = "**This rests on small tanks settling at a level near q*.**"

DECK = """---
marp: true
theme: fi
paginate: true
size: 16:9
---

<!-- _class: lead -->

# Stirred tanks settle into two separate groups of final levels, and the averaged formula only describes the group of tanks that ends fuller

## Water tanks against the average formula, nine settings

---

## Swapping a \u2194 b changes nothing

""" + STAR_BREAKS_BOLD + """

- Mixed 1:100:2 by weight \u2705 and k*q equals m*q
"""


@pytest.mark.parametrize("text, wanted", [
    (STAR_BREAKS_BOLD, STAR_BREAKS_BOLD.replace("q*", "q\\*")),
    ("*The rate is close to (1-a)*0.05 in all rows.*", "*The rate is close to (1-a)\\*0.05 in all rows.*"),
    ("- first n = a*m rows, then k*m rows", "- first n = a\\*m rows, then k\\*m rows"),
    ("| level q* | a*b |\n|---|---|\n| **q*** | *x* |", "| level q\\* | a\\*b |\n|---|---|\n| **q*** | *x* |"),
])
def test_a_star_without_a_partner_is_printed(text: str, wanted: str) -> None:
    assert _stars_as_meant(text) == wanted
    assert _stars_as_meant(wanted) == wanted  # a second pass changes nothing


@pytest.mark.parametrize("text", [
    "**bold** and *italic* and ***both***, **bold with *italic* inside** and **H**ot",
    "***a** b*",
    "**two\nlines**",
    "* one\n* two\n\n***\n\n* * *",
    "- 2 * 3 stays",
    "`a*b` and $z^*$ and $$x^*$$ and [w](https://example.org/a*b) and \\*",
    "```\na*b*c **\n```",
    "這是**重點**文字，*斜體*也是",
    "<!-- _class: lead* -->",
])
def test_marks_code_math_and_list_markers_stay_as_written(text: str) -> None:
    assert _stars_as_meant(text) == text


def test_powerpoint_prints_an_escaped_star_as_a_star_and_keeps_the_bold(tmp_path: Path) -> None:
    from pptx import Presentation

    (tmp_path / "slides.md").write_text(_stars_as_meant(DECK), encoding="utf-8")
    assert render_marp_to_pptx(tmp_path / "slides.md", tmp_path / "slides.pptx")
    runs = [r for s in Presentation(str(tmp_path / "slides.pptx")).slides for sh in s.shapes if sh.has_text_frame
            for p in sh.text_frame.paragraphs for r in p.runs]
    assert any(r.text == STAR_BREAKS_BOLD.strip("*") and r.font.bold for r in runs)
    assert any("k*q equals m*q" in r.text and not r.font.italic for r in runs)
    assert not any("\\" in r.text for r in runs)


def test_powerpoint_reads_no_mark_inside_a_formula_or_code(tmp_path: Path) -> None:
    from pptx import Presentation

    deck = "---\nmarp: true\n---\n\n## Levels\n\n**Level q*** and $x^*$ and $y^*$ from `a*b`, `c*d` in all\n"
    (tmp_path / "slides.md").write_text(_stars_as_meant(deck), encoding="utf-8")
    assert render_marp_to_pptx(tmp_path / "slides.md", tmp_path / "slides.pptx")
    paragraph = next(p for s in Presentation(str(tmp_path / "slides.pptx")).slides for sh in s.shapes if sh.has_text_frame
                     for p in sh.text_frame.paragraphs if "Level q" in "".join(r.text for r in p.runs))
    texts = [r.text for r in paragraph.runs]
    assert not any(r.font.italic for r in paragraph.runs) and not any("$" in t for t in texts)
    assert "a*b" in texts and "c*d" in texts and " in all" in texts


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """``DECK`` as a model's reply, taken through the slide generator with the real Marp."""
    if shutil.which("marp") is None:
        pytest.skip("marp CLI not on PATH")
    import asyncio

    from core.config import Config
    from core.engine import QuestArtifacts

    root = tmp_path_factory.mktemp("deck")
    (root / "paper.md").write_text("# Tanks\n\nText.\n", encoding="utf-8")
    art = QuestArtifacts(quest_id="q", quest_root=root, paper_md=root / "paper.md", figures_dir=None, raw_state={})
    cfg = Config(topic="t", provider={"name": "ollama", "model": "m"}, knowledge={"enabled": False},
                 output={"kinds": ["slides"], "output_dir": str(root)})

    async def reply(self, messages, **kw):  # noqa: ANN001, ANN003
        return DECK

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("core.provider.LLMClient.chat", reply)
        return asyncio.run(slides_mod.SlideGenerator(cfg).generate(art, root))


def test_no_sign_becomes_a_picture_and_the_deck_loads_nothing_from_the_internet(rendered: dict[str, Path]) -> None:
    page = rendered["slides_html"].read_text(encoding="utf-8")
    assert not re.search(r"<img", page)
    assert not re.search(r"(?:src|srcset)=\"https?:|url\(['\"]?https?:|@import ['\"]https?:|<link[^>]+href=\"https?:", page)
    assert "a \u2194 b" in page and "1:100:2 by weight \u2705" in page
    assert "<strong>" + STAR_BREAKS_BOLD.strip("*") + "</strong>" in page


def test_a_long_title_leaves_the_brand_mark_free(rendered: dict[str, Path]) -> None:
    fitz = pytest.importorskip("fitz")
    if "slides_pdf" not in rendered:
        pytest.skip("no browser for Marp's PDF")
    with fitz.open(rendered["slides_pdf"]) as doc:
        page = doc[0]
        mark = page.search_for("FRONTIER INSIGHT")[0]
        words = [w for w in page.get_text("words") if w[4] not in ("FRONTIER", "INSIGHT", "1")]
        assert " ".join(w[4] for w in words).endswith("nine settings")
        assert max(w[3] for w in words) < mark.y0


def test_the_marp_settings_travel_with_the_package() -> None:
    import tomllib

    assert json.loads(slides_mod.MARP_SETTINGS_PATH.read_text(encoding="utf-8"))["options"]["emoji"] == {
        "shortcode": False, "unicode": False}
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    assert "*.json" in data["*"]


def test_the_slide_example_holds_no_sentence_that_reads_as_content() -> None:
    """What stands for the writer's own words in the example slides is in angle brackets, as in the poster's example."""
    prompt = (ROOT / "agents" / "slides.md").read_text(encoding="utf-8")
    examples = re.findall(r"^[ ]*```\n(.*?)^[ ]*```$", prompt, re.DOTALL | re.MULTILINE)
    lines = [ln.strip() for e in examples for ln in e.splitlines() if re.match(r"\s*(#|\*\*)", ln)]
    assert len(lines) == 4
    assert all(re.fullmatch(r"(?:#+ |\*\*)<[^<>]+>(?:\*\*)?", ln) for ln in lines), lines


def test_a_poster_reference_sets_the_math_of_its_title() -> None:
    entry = poster_mod._band_entry({"title": r"Decay $A^0_s\to b^+$ of $T_k$ order & 5% loss", "doi": "10.1/a_b"}, "3")
    band = poster_mod._band_latex([entry], "References", 2, False)
    assert r"[3] Decay $A^0_s\to b^+$ of $T_k$ order \& 5\% loss. doi:10.1/a\_b." in band


def test_a_price_range_on_a_poster_is_money_and_a_formula_before_a_digit_is_math() -> None:
    entry = poster_mod._band_entry({"title": "A $5-$10 lid for tea, $2h$ later"}, "3")
    assert r"[3] A \$5-\$10 lid for tea, $2h$ later." in poster_mod._band_latex([entry], "References", 2, False)
    assert poster_mod._inline_latex(r"a drift of $\pm$1 mm at $h=$3 m") == r"a drift of $\pm$1 mm at $h=$3 m"
    assert poster_mod._inline_latex(r"a $2\times$3 tray") == r"a $2\times$3 tray"
