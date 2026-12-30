"""Text between angle brackets is printed: pandoc takes it for an HTML tag and leaves it out without a word."""
from __future__ import annotations

import subprocess

import pytest

from generation._pandoc import MARKDOWN_READER, find_pandoc, literal_angle_brackets


@pytest.mark.parametrize("typed, kept", [
    ("graph with <k2> = 100", r"graph with \<k2> = 100"),
    ("a<b and b>c", r"a\<b and b>c"),
    ("the mean <s> = 3", r"the mean \<s> = 3"),  # a tag's name, but nothing closes it
    ("| <k> | p<b |", r"| \<k> | p\<b |"),
])
def test_a_word_between_angle_brackets_is_text(typed: str, kept: str) -> None:
    assert literal_angle_brackets(typed) == kept
    assert literal_angle_brackets(kept) == kept


@pytest.mark.parametrize("text", [
    "H<sub>2</sub>O<br>and <b>bold</b>", '<img src="a.png"/>', "<!-- a<b -->", "`a<b>` and ``<k>``", "```\n<k>\n```", "~~~\n<k>\n~~~", "  ```\n<k>\n  ```", "~~~~\n~~~\n<k>\n~~~~", "<header>text</header>", "<section>\ntext\n</section>", "$a<b$ and $$<k>$$",
    r"\(a<b\)", "\\begin{equation}\na<b\n\\end{equation}", "<https://example.org/a>", "<name@example.org>", "p < 0.05 and x <3",
])
def test_tags_code_formulas_comments_and_addresses_stay(text: str) -> None:
    assert literal_angle_brackets(text) == text


def test_the_words_reach_the_typeset_text() -> None:
    pandoc = find_pandoc()
    if pandoc is None:
        pytest.skip("pandoc is not installed")
    said = subprocess.run([str(pandoc), f"--from={MARKDOWN_READER}", "--to=plain"], text=True, capture_output=True, check=True,
                          input=literal_angle_brackets("graph with <k2> = 100, a<b and b>c, H<sub>2</sub>O")).stdout
    assert "<k2> = 100, a<b and b>c" in " ".join(said.split())
