"""Paper output generator.

For each quest, the engine has already written `paper/paper.md` plus any
`figures/` produced by the experiment. The generator (1) hoists the
markdown to the top of the quest output, (2) optionally compiles it to
PDF via pandoc + LaTeX using a format-specific template, and (3) copies
figures and bundle manifest if they exist.

If pandoc or a LaTeX engine is unavailable, PDF generation is skipped
with a warning — the markdown is still produced. The generator also
writes a ``paper/paper_pdf_skipped.md`` file when a PDF was requested
(via ``output.kinds``) but couldn't be produced, so the user discovers
the failure without grepping run logs. Without this, a host missing
pandoc/pdflatex/tectonic silently produces no PDF.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from core import paper_facts as _paper_facts
from core import setup_flow as _setup_flow
from core import supplement as _supplement
from core.citations import to_bibtex, to_csl_json
from core.config import Config, resolve_page_limit
from core.engine import (
    QuestArtifacts,
    build_further_reading,
    cited_references,
    further_reading_listed,
    references_web_listed,
    web_pages_listed,
)
from core.proc_tree import run_tree
from generation._pandoc import BLANK_LINE_RE, MARKDOWN_READER, MATH_SPAN_RE, find_pandoc, formulas_before_digits, literal_angle_brackets
from generation import _cjk
from generation._figure_captions import (
    blank_lines_around_figures,
    figures_in_own_paragraph,
    numbers_off_figure_captions,
)
from generation._headings import strip_heading_numbers
from generation._html_pdf import PDF_LIMIT_S, PDF_TRIAL_LIMIT_S
from generation._keywords import extract_keywords
from generation._pdf_engine import find_pdf_engine as _find_pdf_engine_impl
from generation._unicode_fonts import find_fonts


# Unicode math + typographic glyphs LLMs routinely emit that
# ``pdflatex`` + ``\usepackage[utf8]{inputenc}`` can't handle on its
# own. Maps each char to a LaTeX replacement that works in BOTH text
# and math contexts (``\ensuremath`` flips into math mode if
# necessary) — except the two dashes (ligatures of the TEXT fonts) and the
# super/subscript glyphs (a double script when two meet), which are set
# differently INSIDE a math span (see ``_LATEX_MATH_OVERRIDES``).
# Every entry is the glyph's exact LaTeX form, used by both engines outside
# code (XeLaTeX would set most glyphs as they are, but in math a glyph needs
# its command). A glyph in no map is set as itself by XeLaTeX (from a fallback
# font when the text font lacks it); under pdflatex inputenc sets it or the
# paper is marked not typeset (see ``_prepare_unicode``). Code is never
# rewritten.
_LATEX_UNICODE_REPLACEMENTS: dict[str, str] = {
    # Math operators
    "×": r"\ensuremath{\times}",        # ×
    "÷": r"\ensuremath{\div}",          # ÷
    "±": r"\ensuremath{\pm}",           # ±
    "−": r"\ensuremath{-}",             # − (minus sign, distinct from hyphen)
    "≈": r"\ensuremath{\approx}",       # ≈
    "≠": r"\ensuremath{\neq}",          # ≠
    "≤": r"\ensuremath{\leq}",          # ≤
    "≥": r"\ensuremath{\geq}",          # ≥
    "∝": r"\ensuremath{\propto}",       # ∝
    "∞": r"\ensuremath{\infty}",        # ∞
    "·": r"\ensuremath{\cdot}",         # ·
    "⋅": r"\ensuremath{\cdot}",         # ⋅
    "∑": r"\ensuremath{\sum}",          # ∑
    "∫": r"\ensuremath{\int}",          # ∫
    "∂": r"\ensuremath{\partial}",      # ∂
    "∇": r"\ensuremath{\nabla}",        # ∇
    "√": r"\ensuremath{\sqrt{}}",       # √ (bare; users wanting body need explicit LaTeX)
    # Arrows
    "→": r"\ensuremath{\rightarrow}",   # →
    "←": r"\ensuremath{\leftarrow}",    # ←
    "⇒": r"\ensuremath{\Rightarrow}",   # ⇒
    "⇔": r"\ensuremath{\Leftrightarrow}",   # ⇔
    # Superscripts (common in formulas like 10^4)
    "²": r"\ensuremath{^{2}}",          # ²
    "³": r"\ensuremath{^{3}}",          # ³
    "¹": r"\ensuremath{^{1}}",          # ¹
    "⁰": r"\ensuremath{^{0}}",          # ⁰
    "⁴": r"\ensuremath{^{4}}",          # ⁴
    "⁵": r"\ensuremath{^{5}}",          # ⁵
    "⁶": r"\ensuremath{^{6}}",          # ⁶
    "⁷": r"\ensuremath{^{7}}",          # ⁷
    "⁸": r"\ensuremath{^{8}}",          # ⁸
    "⁹": r"\ensuremath{^{9}}",          # ⁹
    # Superscript signs/parens/n — complete the superscript set so units
    # like ``cm⁻³`` and ``s⁻¹`` compile (U+207A–U+207F).
    "⁻": r"\ensuremath{^{-}}",          # ⁻ superscript minus (U+207B)
    "⁺": r"\ensuremath{^{+}}",          # ⁺ superscript plus (U+207A)
    "⁼": r"\ensuremath{^{=}}",          # ⁼ superscript equals (U+207C)
    "⁽": r"\ensuremath{^{(}}",          # ⁽ superscript left paren (U+207D)
    "⁾": r"\ensuremath{^{)}}",          # ⁾ superscript right paren (U+207E)
    "ⁿ": r"\ensuremath{^{n}}",          # ⁿ superscript n (U+207F)
    # Subscripts — chemical/physics notation like ``H₂O`` or ``N₋`` (U+2080–U+208E).
    "₀": r"\ensuremath{_{0}}",          # ₀
    "₁": r"\ensuremath{_{1}}",          # ₁
    "₂": r"\ensuremath{_{2}}",          # ₂
    "₃": r"\ensuremath{_{3}}",          # ₃
    "₄": r"\ensuremath{_{4}}",          # ₄
    "₅": r"\ensuremath{_{5}}",          # ₅
    "₆": r"\ensuremath{_{6}}",          # ₆
    "₇": r"\ensuremath{_{7}}",          # ₇
    "₈": r"\ensuremath{_{8}}",          # ₈
    "₉": r"\ensuremath{_{9}}",          # ₉
    "₊": r"\ensuremath{_{+}}",          # ₊ subscript plus (U+208A)
    "₋": r"\ensuremath{_{-}}",          # ₋ subscript minus (U+208B)
    # Degrees + typography
    "°": r"\ensuremath{^{\circ}}",      # °
    "—": "---",                          # — em dash
    "–": "--",                           # – en dash
    "…": r"\ldots{}",                   # …
    "«": "``",                           # «
    "»": "''",                           # »
    "“": "``",                           # "
    "”": "''",                           # "
    "‘": "`",                            # '
    "’": "'",                            # '
    # Common Greek letters (lowercase) — full set; LLMs use these
    # bare in prose like "α = 0.05".
    "α": r"\ensuremath{\alpha}",
    "β": r"\ensuremath{\beta}",
    "γ": r"\ensuremath{\gamma}",
    "δ": r"\ensuremath{\delta}",
    "ε": r"\ensuremath{\varepsilon}",   # U+03B5 is the open epsilon, LaTeX's \varepsilon
    "ζ": r"\ensuremath{\zeta}",
    "η": r"\ensuremath{\eta}",
    "θ": r"\ensuremath{\theta}",
    "ι": r"\ensuremath{\iota}",
    "κ": r"\ensuremath{\kappa}",
    "λ": r"\ensuremath{\lambda}",
    "μ": r"\ensuremath{\mu}",
    "ν": r"\ensuremath{\nu}",
    "ξ": r"\ensuremath{\xi}",
    "π": r"\ensuremath{\pi}",
    "ρ": r"\ensuremath{\rho}",
    "σ": r"\ensuremath{\sigma}",
    "τ": r"\ensuremath{\tau}",
    "φ": r"\ensuremath{\varphi}",
    "χ": r"\ensuremath{\chi}",
    "ψ": r"\ensuremath{\psi}",
    "ω": r"\ensuremath{\omega}",
    # Common uppercase Greek (only the ones not identical to Latin)
    "Γ": r"\ensuremath{\Gamma}",
    "Δ": r"\ensuremath{\Delta}",
    "Θ": r"\ensuremath{\Theta}",
    "Λ": r"\ensuremath{\Lambda}",
    "Ξ": r"\ensuremath{\Xi}",
    "Π": r"\ensuremath{\Pi}",
    "Σ": r"\ensuremath{\Sigma}",
    "Φ": r"\ensuremath{\Phi}",
    "Ψ": r"\ensuremath{\Psi}",
    "Ω": r"\ensuremath{\Omega}",
    # Sets, logic and relations: a model writes "load ∈ {0.9, 1.5}" in prose, and pdflatex stopped on the first "∈"
    # (every run of one model; the PDF fell back to another renderer and the page-limit check was skipped).
    "∈": r"\ensuremath{\in}",
    "∉": r"\ensuremath{\notin}",
    "∋": r"\ensuremath{\ni}",
    "⊂": r"\ensuremath{\subset}",
    "⊆": r"\ensuremath{\subseteq}",
    "⊃": r"\ensuremath{\supset}",
    "⊇": r"\ensuremath{\supseteq}",
    "∪": r"\ensuremath{\cup}",
    "∩": r"\ensuremath{\cap}",
    "∖": r"\ensuremath{\setminus}",
    "∅": r"\ensuremath{\emptyset}",
    "∀": r"\ensuremath{\forall}",
    "∃": r"\ensuremath{\exists}",
    "¬": r"\ensuremath{\neg}",
    "∧": r"\ensuremath{\wedge}",
    "∨": r"\ensuremath{\vee}",
    "≡": r"\ensuremath{\equiv}",
    "∼": r"\ensuremath{\sim}",
    "≃": r"\ensuremath{\simeq}",
    "≅": r"\ensuremath{\cong}",
    "≪": r"\ensuremath{\ll}",
    "≫": r"\ensuremath{\gg}",
    "∓": r"\ensuremath{\mp}",
    "↔": r"\ensuremath{\leftrightarrow}",
    "⇐": r"\ensuremath{\Leftarrow}",
    "↦": r"\ensuremath{\mapsto}",
    "∘": r"\ensuremath{\circ}",
    "⊗": r"\ensuremath{\otimes}",
    "⊕": r"\ensuremath{\oplus}",
    "∥": r"\ensuremath{\parallel}",
    "⟨": r"\ensuremath{\langle}",
    "⟩": r"\ensuremath{\rangle}",
    "ℝ": r"\ensuremath{\mathbb{R}}",
    "ℕ": r"\ensuremath{\mathbb{N}}",
    "ℤ": r"\ensuremath{\mathbb{Z}}",
    "ℚ": r"\ensuremath{\mathbb{Q}}",
    "ℂ": r"\ensuremath{\mathbb{C}}",
    "′": r"\ensuremath{'}",
    "″": r"\ensuremath{''}",
    "‰": r"\ensuremath{\text{\textperthousand}}",  # \text: the symbol is text-only, and a $5‰$ is math
    # Invisible / zero-width format characters an LLM silently emits
    # (copy-paste from rendered text, tokenizer artifacts). They render
    # as nothing but pdflatex still hard-errors ("Unicode character …
    # not set up for use with LaTeX") — a single U+200B broke a real
    # poster compile, and the emoji strip + Greek map didn't catch it
    # (zero-width chars live in General Punctuation, outside both). Strip
    # the zero-width ones; normalize the exotic spaces to a plain space.
    "​": "",   # zero-width space
    "‌": "",   # zero-width non-joiner
    "‍": "",   # zero-width joiner
    "⁠": "",   # word joiner
    "﻿": "",   # zero-width no-break space / BOM
    "­": "",   # soft hyphen
    " ": " ",  # no-break space
    " ": " ",  # figure space
    " ": " ",  # thin space
    " ": " ",  # narrow no-break space
}

def _script(kind: str, text: str) -> str:
    return "\\ensuremath{" + kind + "{" + text + "}}"


def _math(command: str) -> str:
    return "\\ensuremath{" + command + "}"


# More glyphs a model writes. A subscript parenthesis (U+208D) and a macron (U+0304,
# below) each stopped the PDF of a real paper. Every entry is the glyph's exact LaTeX
# form: a glyph is set as itself (XeLaTeX), mapped to the command that means the same,
# or the paper is not typeset. Nothing is mapped to a different letter, a ``?``, or
# dropped.
_MORE_GLYPHS: dict[str, str] = {
    "₌": _script("_", "="), "₍": _script("_", "("), "₎": _script("_", ")"),
    # Subscript letters (U+2090-U+209C, U+1D62-U+1D6A, U+2C7C) and superscript letters.
    **{chr(code): _script("_", letter) for code, letter in (
        (0x2090, "a"), (0x2091, "e"), (0x2092, "o"), (0x2093, "x"), (0x2095, "h"), (0x2096, "k"),
        (0x2097, "l"), (0x2098, "m"), (0x2099, "n"), (0x209A, "p"), (0x209B, "s"), (0x209C, "t"),
        (0x1D62, "i"), (0x1D63, "r"), (0x1D64, "u"), (0x1D65, "v"), (0x2C7C, "j"),
    )},
    **{chr(code): _script("^", letter) for code, letter in (
        (0x1D43, "a"), (0x1D47, "b"), (0x1D9C, "c"), (0x1D48, "d"), (0x1D49, "e"), (0x1D4F, "k"),
        (0x1D50, "m"), (0x1D56, "p"), (0x1D57, "t"), (0x02E3, "x"), (0x2071, "i"),
    )},
    # Greek variants and letter-like symbols. U+03F5 is the lunate epsilon, LaTeX's \epsilon.
    "ϕ": _math("\\phi"), "ϑ": _math("\\vartheta"), "ϵ": _math("\\epsilon"),
    "ϱ": _math("\\varrho"), "ς": _math("\\varsigma"), "ϖ": _math("\\varpi"),
    "ℓ": _math("\\ell"), "ℏ": _math("\\hbar"), "ℵ": _math("\\aleph"),
    # Operators, relations, arrows, brackets.
    "∗": _math("\\ast"), "∙": _math("\\bullet"), "∣": _math("\\mid"),
    "∕": "/", "⁄": "/", "∶": ":", "≔": ":=",
    "↑": _math("\\uparrow"), "↓": _math("\\downarrow"),
    "↗": _math("\\nearrow"), "↘": _math("\\searrow"),
    "⟶": _math("\\longrightarrow"), "⟹": _math("\\Longrightarrow"),
    "≜": _math("\\triangleq"), "≲": _math("\\lesssim"), "≳": _math("\\gtrsim"),
    "≺": _math("\\prec"), "≻": _math("\\succ"), "⊥": _math("\\perp"),
    "∠": _math("\\angle"), "∮": _math("\\oint"), "∏": _math("\\prod"),
    "⌈": _math("\\lceil"), "⌉": _math("\\rceil"),
    "⌊": _math("\\lfloor"), "⌋": _math("\\rfloor"),
    "‖": _math("\\|"), "✓": _math("\\checkmark"), "✔": _math("\\checkmark"),
    "□": _math("\\square"), "■": _math("\\blacksquare"),
    "℃": _math("^{\\circ}") + "C", "℉": _math("^{\\circ}") + "F",
    # The increment sign (Option-J on a Mac) is a capital delta; the up tack is the
    # transpose; slanted and double-line relations and the negated ones.
    "∆": _math("\\Delta"), "⊤": _math("\\top"), "⟂": _math("\\perp"),
    "⩽": _math("\\leqslant"), "⩾": _math("\\geqslant"), "≦": _math("\\leqq"), "≧": _math("\\geqq"),
    "≮": _math("\\nless"), "≯": _math("\\ngtr"), "≰": _math("\\nleq"), "≱": _math("\\ngeq"),
    "≉": _math("\\not\\approx"), "≢": _math("\\not\\equiv"), "∤": _math("\\nmid"),
    "∦": _math("\\nparallel"), "⊄": _math("\\not\\subset"), "⊅": _math("\\not\\supset"),
    "⊈": _math("\\nsubseteq"), "⊉": _math("\\nsupseteq"), "∌": _math("\\not\\ni"),
    "⨯": _math("\\times"), "⋆": _math("\\star"), "∛": _math("\\sqrt[3]{}"), "∜": _math("\\sqrt[4]{}"),
    "‴": _math("'''"),
    # Capital Greek letters drawn like Latin ones are set as that letter, upright as
    # LaTeX sets the other capital Greek letters; small omicron is an o.
    **{greek: _math("\\mathrm{" + latin + "}") for greek, latin in zip("ΑΒΕΖΗΙΚΜΝΟΡΤΧ", "ABEZHIKMNOPTX")},
    "Υ": _math("\\Upsilon"), "ο": _math("o"),
    # Dashes, hyphens, quotes and spaces of other widths.
    "―": "---", "‑": "-", "‐": "-", "‒": "--", "‚": ",", "„": ",,",
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ", "　": " ",
    "‎": "", "‏": "", "‪": "", "‫": "", "‬": "", "⁠": "",
    "️": "", "︎": "",   # variation selectors that follow an emoji or a symbol
}
for _glyph, _latex in _MORE_GLYPHS.items():
    _LATEX_UNICODE_REPLACEMENTS.setdefault(_glyph, _latex)


def _inner(latex: str) -> str:
    """``\\alpha`` from ``\\ensuremath{\\alpha}``; the text as it is otherwise."""
    m = re.fullmatch(r"\\ensuremath\{(.*)\}", latex)
    return m.group(1) if m else latex


def _letter_in_math(ch: str) -> str | None:
    """How ``ch`` (a Latin or Greek letter, or a digit) is written in math, or None."""
    if ch.isascii() and ch.isalnum():
        return ch
    latex = _LATEX_UNICODE_REPLACEMENTS.get(ch)
    return _inner(latex) if latex and latex.startswith("\\ensuremath{\\") else None


def _script_letters() -> dict[str, str]:
    """Every superscript and subscript letter Unicode has (``ᵀ``, ``ʰ``, ``ᵝ``, ``ᵢ``) as
    the script it is, read off Unicode's own decomposition (``<super> T``). The
    transpose and the conjugate transpose are upright sans, as they are written."""
    found: dict[str, str] = {}
    ranges = ((0x02B0, 0x02FF), (0x1D2C, 0x1D6A), (0x1D9B, 0x1DBF), (0x2070, 0x209F),
              (0x2C7C, 0x2C7D), (0xA69C, 0xA69D), (0xA770, 0xA770), (0xA7F8, 0xA7F9), (0xAB5C, 0xAB5F))
    for lo, hi in ranges:
        for code in range(lo, hi + 1):
            parts = unicodedata.decomposition(chr(code)).split()
            if len(parts) != 2 or parts[0] not in ("<super>", "<sub>"):
                continue
            base = chr(int(parts[1], 16))
            inner = _letter_in_math(base)
            if inner is None:
                continue
            if base in "TH" and parts[0] == "<super>":
                inner = "\\mathsf{" + base + "}"
            found[chr(code)] = _script("^" if parts[0] == "<super>" else "_", inner)
    return found


# Unicode's mathematical alphanumerics (U+1D400-U+1D7FF) by the style their name gives.
_MATH_STYLES: tuple[tuple[str, str, bool], ...] = (
    # (name prefix, command, letters only in upper case)
    ("MATHEMATICAL BOLD ITALIC ", "\\boldsymbol", False),
    ("MATHEMATICAL BOLD SCRIPT ", "\\mathcal", True),
    ("MATHEMATICAL BOLD FRAKTUR ", "\\mathfrak", False),
    ("MATHEMATICAL SANS-SERIF BOLD ITALIC ", "\\mathsf", False),
    ("MATHEMATICAL SANS-SERIF BOLD ", "\\mathsf", False),
    ("MATHEMATICAL SANS-SERIF ITALIC ", "\\mathsf", False),
    ("MATHEMATICAL SANS-SERIF ", "\\mathsf", False),
    ("MATHEMATICAL BOLD ", "\\mathbf", False),
    ("MATHEMATICAL ITALIC ", "", False),
    ("MATHEMATICAL SCRIPT ", "\\mathcal", True),
    ("MATHEMATICAL FRAKTUR ", "\\mathfrak", False),
    ("MATHEMATICAL DOUBLE-STRUCK ", "\\mathbb", True),
    ("MATHEMATICAL MONOSPACE ", "\\mathtt", False),
)


def _math_alphanumerics() -> dict[str, str]:
    """``𝐱`` as ``\\mathbf{x}``, ``𝑥`` as ``x``, ``ℬ``-style capitals as ``\\mathcal{B}``:
    each styled letter as the LaTeX style it names. A style LaTeX's fonts do not have
    for that letter (a double-struck digit, a small script letter) is left out."""
    found: dict[str, str] = {}
    for code in range(0x1D400, 0x1D800):
        ch = chr(code)
        name = unicodedata.name(ch, "")
        parts = unicodedata.decomposition(ch).split()
        if len(parts) != 2 or parts[0] != "<font>":
            continue
        base = chr(int(parts[1], 16))
        inner = _letter_in_math(base)
        if inner is None:
            continue
        for prefix, command, upper_only in _MATH_STYLES:
            if name.startswith(prefix):
                if upper_only and not (base.isascii() and base.isupper()):
                    break
                if command in ("\\mathbf", "\\mathsf", "\\mathtt", "\\mathcal", "\\mathfrak", "\\mathbb") \
                        and not base.isascii():
                    command = "\\boldsymbol" if "BOLD" in prefix else ""
                found[ch] = _math(command + "{" + inner + "}" if command else inner)
                break
    return found


for _glyph, _latex in {**_script_letters(), **_math_alphanumerics()}.items():
    _LATEX_UNICODE_REPLACEMENTS.setdefault(_glyph, _latex)


def _vulgar_fractions() -> dict[str, str]:
    """``⅓`` as ``\\tfrac{1}{3}``, from Unicode's ``<fraction> 1 ⁄ 3``."""
    found: dict[str, str] = {}
    for code in [*range(0xBC, 0xBF), *range(0x2150, 0x2160), 0x2189]:
        parts = unicodedata.decomposition(chr(code)).split()
        if not parts or parts[0] != "<fraction>" or "2044" not in parts:
            continue
        cut = parts.index("2044")
        top = "".join(chr(int(p, 16)) for p in parts[1:cut])
        bottom = "".join(chr(int(p, 16)) for p in parts[cut + 1:])
        if top.isdigit() and bottom.isdigit():
            found[chr(code)] = _math("\\tfrac{" + top + "}{" + bottom + "}")
    return found


# Glyphs a Unicode engine sets as they are, which pdflatex's fonts do not have: their
# LaTeX form, used only when the paper is typeset with pdflatex. A double-struck digit
# (the indicator 𝟙) is bold under pdflatex, the usual way to write it without bbm.
_PDFLATEX_ONLY: dict[str, str] = {
    **_vulgar_fractions(),
    **{chr(0x1D7D8 + d): _math("\\mathbf{" + str(d) + "}") for d in range(10)},
    "★": _math("\\bigstar"),
}
for _glyph, _latex in _PDFLATEX_ONLY.items():
    _LATEX_UNICODE_REPLACEMENTS.setdefault(_glyph, _latex)

# A private-use code point (U+E000..U+F8FF) is assigned no character by Unicode: it means
# something only inside the font of the file it was copied from (a scraped page title can
# carry a copyright sign of a symbol font as U+F6D9), so no font here can set it and LaTeX
# has no form for it. It is left off the typeset copy and listed in the render record
# like any other invisible character; the paper's own paper.md keeps it.
for _cp in range(0xE000, 0xF900):
    _LATEX_UNICODE_REPLACEMENTS.setdefault(chr(_cp), "")

# Pre-compile a translator for str.translate — that path is faster
# than a chained str.replace and Python's translate handles multi-
# char destination strings transparently.
_LATEX_UNICODE_TRANSLATOR = str.maketrans(_LATEX_UNICODE_REPLACEMENTS)

# Two kinds of entry above mean something else INSIDE a math span.
#
# * ``--`` and ``---`` are not dashes there: they are two and three minus signs
#   ("0.322 - -0.338" for a range written ``$0.322–0.338$``). A dash is a
#   ligature of the text fonts, so in math it is set by ``\text{}``.
# * ``\ensuremath{^{-}}`` is a bare ``^{-}`` in math, so two script glyphs in a
#   row (``10⁻³``, ``x₁₂``) are a double script and stop the compile. In text
#   each is its own ``$..$`` and nothing happens. In math a run of them is set
#   as ONE script (``10^{-3}``), which is what the writer meant.
#
# The rest of the map is right in math: the other ``\ensuremath`` entries are
# math already, the empty strings and the spaces vanish in it, and a curly quote
# is left as the map has it (bare in math it is a prime, ``f’(x)``; inside a
# ``\text{}`` it is a quote; both are what the writer typed). A ``--`` the writer
# typed in math stays as written.
_LATEX_MATH_OVERRIDES: dict[str, str] = {
    "—": r"\text{---}",   # — em dash
    "–": r"\text{--}",    # – en dash
}
_LATEX_MATH_TRANSLATOR = str.maketrans({**_LATEX_UNICODE_REPLACEMENTS, **_LATEX_MATH_OVERRIDES})
# Under XeLaTeX the glyphs of ``_PDFLATEX_ONLY`` are set as they are.
_UNICODE_ENGINE_TEXT_TRANSLATOR = {
    k: v for k, v in _LATEX_UNICODE_TRANSLATOR.items() if chr(k) not in _PDFLATEX_ONLY
}
_UNICODE_ENGINE_MATH_TRANSLATOR = {
    k: v for k, v in _LATEX_MATH_TRANSLATOR.items() if chr(k) not in _PDFLATEX_ONLY
}

# The super/subscript entries of the map, read off it: glyph -> ("^" or "_", what
# goes in the braces). ``°`` is one of them (``^{\circ}``).
_SCRIPT_GLYPH_LATEX_RE = re.compile(r"\\ensuremath\{([\^_])\{(.*)\}\}")
_SCRIPT_GLYPHS: dict[str, tuple[str, str]] = {
    glyph: (script.group(1), script.group(2))
    for glyph, latex in _LATEX_UNICODE_REPLACEMENTS.items()
    if (script := _SCRIPT_GLYPH_LATEX_RE.fullmatch(latex))
}
# Two or more glyphs of the same kind in a row.
_SCRIPT_GLYPH_RUN_RE = re.compile("|".join(
    "[" + re.escape("".join(g for g, (kind, _) in _SCRIPT_GLYPHS.items() if kind == wanted)) + "]{2,}"
    for wanted in "^_"
))


def _script_glyph_runs_as_one_script(math: str) -> str:
    """``10⁻³`` in math as ``10\\ensuremath{^{-3}}``: one script, not two."""
    def merged(m: "re.Match[str]") -> str:
        kind = _SCRIPT_GLYPHS[m.group(0)[0]][0]
        return "\\ensuremath{" + kind + "{" + "".join(_SCRIPT_GLYPHS[c][1] for c in m.group(0)) + "}}"

    return _SCRIPT_GLYPH_RUN_RE.sub(merged, math)


# A combining mark after a letter (``x`` + U+0304 is "x-bar"): pdflatex stops on
# the mark, and Unicode has no single character for most such letters. The text is
# put in NFC first, so a mark that has a composed letter (``e`` + U+0302 is ``ê``,
# ``=`` + U+0338 is ``≠``) is that letter before this runs.
_COMBINING_RE = re.compile(r"(\w)([̀-ͯ⃐-⃿]+)")
_COMBINING_ACCENTS: dict[int, str] = {
    0x0300: "\\grave", 0x0301: "\\acute", 0x0302: "\\hat", 0x0303: "\\tilde", 0x0304: "\\bar",
    0x0305: "\\overline", 0x0306: "\\breve", 0x0307: "\\dot", 0x0308: "\\ddot", 0x030a: "\\mathring",
    0x030c: "\\check", 0x0332: "\\underline", 0x20d7: "\\vec", 0x20db: "\\dddot",
}


def _accented_letter(match: "re.Match[str]") -> str:
    """``x`` + a combining macron as ``\\ensuremath{\\bar{x}}``. A mark LaTeX has no
    accent for here is left as written, with its letter: XeLaTeX sets it, and pdflatex
    stops on it, so the paper is marked not typeset; it is never dropped."""
    base, marks = match.group(1), match.group(2)
    if not all(ord(mark) in _COMBINING_ACCENTS for mark in marks):
        return match.group(0)
    latex = _LATEX_UNICODE_REPLACEMENTS.get(base)
    if latex is not None and latex.startswith("\\ensuremath{\\"):
        inner = _inner(latex)
    elif base.isascii() and base.isalnum():
        inner = base
    else:
        return match.group(0)
    for mark in marks:
        inner = f"{_COMBINING_ACCENTS[ord(mark)]}{{{inner}}}"
    return "\\ensuremath{" + inner + "}"


# A LaTeX command written with a combining mark after it (``\Pi`` + U+0302). NFC would
# join the mark to the command's last letter (``\P`` + ``î``: the pilcrow and an i-hat,
# typeset), so a mark with a LaTeX accent becomes that accent over the command first, and
# one without is kept out of NFC and left as written: the engine then stops on it or
# reports it missing, and the paper is marked not typeset.
_COMMAND_MARK_RE = re.compile(r"(\\[A-Za-z]+)([̀-ͯ⃐-⃿]+)")


def _command_accents_counted(segment: str, counts, where: str) -> str:
    """``\\Pi`` + U+0302 as ``\\ensuremath{\\hat{\\Pi}}``; a command whose marks are
    not all LaTeX accents is left as written."""
    def one(match: "re.Match[str]") -> str:
        command, marks = match.group(1), match.group(2)
        if not all(ord(mark) in _COMBINING_ACCENTS for mark in marks):
            return match.group(0)
        inner = command
        for mark in marks:
            inner = f"{_COMBINING_ACCENTS[ord(mark)]}{{{inner}}}"
        out = "\\ensuremath{" + inner + "}"
        counts[(match.group(0), out, where)] += 1
        return out

    return _COMMAND_MARK_RE.sub(one, segment)


def _nfc_keeping_commands(segment: str) -> str:
    """``segment`` in NFC, except a LaTeX command and the combining marks after it,
    which stay exactly as written (NFC must never merge a mark into a command name)."""
    out: list[str] = []
    pos = 0
    for match in _COMMAND_MARK_RE.finditer(segment):
        out.append(unicodedata.normalize("NFC", segment[pos:match.start()]))
        out.append(match.group(0))
        pos = match.end()
    out.append(unicodedata.normalize("NFC", segment[pos:]))
    return "".join(out)


@dataclass
class _UnicodeSource:
    """The paper's source ready for one TeX engine, and what was done to its glyphs."""

    text: str
    # (glyph, what it became, where: "text", "math" or "code") -> how many times.
    replacements: "Counter[tuple[str, str, str]]"
    # Glyphs neither a font nor an exact LaTeX form can set: the paper is not typeset.
    not_set: list[str]
    # LaTeX for ``fi_unicode.tex`` (fallback fonts, the code font, code glyphs).
    header: str = ""
    code_font: str | None = None

    def record(self) -> list[dict]:
        """The replacements for ``.fi/paper_render.json``, most frequent first."""
        return [
            {"glyph": glyph, "code_point": "+".join(f"U+{ord(c):04X}" for c in glyph),
             "became": became, "where": where, "count": count}
            for (glyph, became, where), count in sorted(self.replacements.items(), key=lambda kv: (-kv[1], kv[0]))
        ]


def _translate_counted(segment: str, table: dict, counts, where: str) -> str:
    for ch in set(segment):
        if ord(ch) in table and table[ord(ch)] != ch:
            counts[(ch, table[ord(ch)] or "(nothing: an invisible character)", where)] += segment.count(ch)
    return segment.translate(table)


def _accents_counted(segment: str, counts, where: str) -> str:
    def one(match: "re.Match[str]") -> str:
        out = _accented_letter(match)
        if out != match.group(0):
            counts[(match.group(0), out, where)] += 1
        return out

    return _COMBINING_RE.sub(one, segment)


def _sanitize_unicode_for_latex(markdown: str, *, rewrite_code: bool = True) -> str:
    """The pdflatex form of ``markdown``: each glyph of the maps above as its exact
    LaTeX (``≈`` is ``\\ensuremath{\\approx}``), a letter with a combining accent as a
    math accent (``x̄`` is ``\\ensuremath{\\bar{x}}``), after NFC. A glyph in no map is
    left as it is: inputenc sets many (``₩``, ``‰``, ``‹``), and on one it cannot set
    pdflatex stops and the paper is marked not typeset. Nothing is replaced by another
    letter, a ``?``, or dropped.

    A math span (``$..$``, ``$$..$$``, ``\\(..\\)``, ``\\[..\\]``, found by pandoc's own
    rules) takes :data:`_LATEX_MATH_OVERRIDES` for the dashes, so ``$0.322–0.338$``
    prints a dash between the numbers, and sets a run of super/subscript glyphs as one
    script (``$10⁻³$`` is ``10^{-3}``). Code is rewritten as prose is when
    ``rewrite_code`` (the poster); the paper keeps its code as written (see
    :func:`_prepare_unicode`)."""
    return _prepare_unicode(markdown, fonts=None, rewrite_code=rewrite_code).text


# Where a URL or an HTML comment sits in the text: a glyph there is never wrapped in a
# font command, which would change the address.
_NO_WRAP_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}|\]\([^)\s]*|<https?://[^>]*>|https?://[^\s)>\]]+|<!--.*?-->", re.DOTALL)
_FONT_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_BRACE_AFTER_GLYPH_RE = re.compile(r"(?<=[^\x00-\x7f])\{")


def _font_command(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = _FONT_LETTERS[rest] + letters
    return "\\FIfont" + letters


def _clusters(text: str) -> list[str]:
    """``text`` cut into characters, each with the combining marks after it."""
    out: list[str] = []
    for ch in text:
        if out and unicodedata.category(ch).startswith("M"):
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _wrap_for_fonts(segment: str, fonts, cjk: bool, used: dict, not_set: list[str], counts, where: str) -> str:
    """``segment`` with every run of glyphs the text fonts lack wrapped in the command
    of the fallback font that sets them (``\\FIfontB{Колмогоров}``). A glyph no font
    sets is added to ``not_set``. URLs and HTML comments are left as they are."""
    from generation._unicode_fonts import unsupported_script

    protected = [(m.start(), m.end()) for m in _NO_WRAP_RE.finditer(segment)]
    out: list[str] = []
    run: list[str] = []
    run_font = None
    pos = 0

    def flush() -> None:
        nonlocal run, run_font
        if run:
            glyphs = "".join(run)
            out.append(used.setdefault(run_font.name, (_font_command(len(used)), run_font))[0] + "{" + glyphs + "}")
            for cluster in run:
                counts[(cluster, f"itself, in {run_font.name}", where)] += 1
            run, run_font = [], None

    for cluster in _clusters(segment):
        start = pos
        pos += len(cluster)
        codes = [ord(c) for c in cluster]
        if all(code < 0x80 for code in codes) or any(lo <= start < hi for lo, hi in protected):
            flush()
            out.append(cluster)
            continue
        # In math a character is looked up in the math fonts, so any glyph left there is
        # set from a font in text mode, even one the text fonts have.
        if (where != "math" and all(fonts.in_text_fonts(code) for code in codes)) or (cjk and _cjk.has_cjk(cluster)):
            flush()
            out.append(cluster)
            continue
        if any(unsupported_script(code) for code in codes):
            flush()
            not_set.append(cluster)
            out.append(cluster)
            continue
        font = fonts.fallback_for(codes)
        if font is None:
            flush()
            if fonts.known:
                not_set.append(cluster)
            out.append(cluster)
            continue
        if run_font is not None and run_font.name != font.name:
            flush()
        run_font = font
        run.append(cluster)
    flush()
    return "".join(out)


def _code_glyphs(markdown: str) -> list[str]:
    return [
        cluster for segment, is_code in _split_code_segments(markdown) if is_code
        for cluster in _clusters(segment) if any(ord(c) >= 0x80 for c in cluster)
    ]


def _prepare_unicode(
    markdown: str, *, fonts=None, cjk: bool = False, rewrite_code: bool = False,
) -> _UnicodeSource:
    """``markdown`` made ready for the TeX engine, with a record of every replacement.

    ``fonts`` is the :class:`generation._unicode_fonts.FontPlan` of a Unicode engine
    (XeLaTeX), or None for pdflatex. Outside code, both engines: NFC, a letter with a
    combining accent as the math accent, each glyph of the maps as its exact LaTeX.
    Then, under XeLaTeX, a glyph the text fonts lack is wrapped in a fallback font that
    has it (set as itself); under pdflatex the maps also give the forms of
    ``_PDFLATEX_ONLY`` (``⅓`` is ``\\tfrac{1}{3}``). Code is never rewritten (unless
    ``rewrite_code``): XeLaTeX sets it in a code font that has all of its glyphs, and
    pdflatex gets ``\\DeclareUnicodeCharacter`` for the code's mapped glyphs, which
    holds in verbatim text too. A glyph nothing can set is listed in ``not_set``."""
    from collections import Counter

    counts: Counter = Counter()
    not_set: list[str] = []
    used: dict = {}
    unicode_engine = fonts is not None
    text_table = _UNICODE_ENGINE_TEXT_TRANSLATOR if unicode_engine else _LATEX_UNICODE_TRANSLATOR
    math_table = _UNICODE_ENGINE_MATH_TRANSLATOR if unicode_engine else _LATEX_MATH_TRANSLATOR
    out: list[str] = []
    for segment, is_code in _split_code_segments(markdown):
        if is_code and not rewrite_code:
            out.append(segment)
            continue
        if is_code:
            pieces = [(_accents_counted(segment, counts, "code"), False)]
        else:
            # A letter or command with a combining mark becomes its accent before NFC
            # where an accent is meant: in math (``y`` + U+0302 is ``\hat{y}``, not an
            # upright ``ŷ``) and after a command (never merged into its name). In prose
            # NFC composes the letter (``e`` + U+0302 is ``ê``), and the rest after it.
            pieces = []
            for piece, is_math in _split_math_segments(segment):
                where = "math" if is_math else "text"
                piece = _command_accents_counted(piece, counts, where)
                if is_math:
                    piece = _nfc_keeping_commands(_accents_counted(piece, counts, where))
                else:
                    piece = _accents_counted(_nfc_keeping_commands(piece), counts, where)
                pieces.append((piece, is_math))
        for piece, is_math in pieces:
            where = "code" if is_code else "math" if is_math else "text"
            if is_math:
                piece = _translate_counted(_script_glyph_runs_as_one_script(piece), math_table, counts, where)
            else:
                if not is_code:
                    # A glyph may become a LaTeX command (``\\ensuremath{..}``), and pandoc
                    # would read a brace right after it as that command's argument: the
                    # braces of ``𝟙{X>0}`` vanished. Escaped, it is the same literal brace.
                    piece = _BRACE_AFTER_GLYPH_RE.sub(r"\\{", piece)
                piece = _translate_counted(piece, text_table, counts, where)
            if unicode_engine and (not is_code or rewrite_code):
                piece = _wrap_for_fonts(piece, fonts, cjk, used, not_set, counts, where)
            out.append(piece)
    text = "".join(out)

    header: list[str] = []
    code_font = None
    code = [] if rewrite_code else _code_glyphs(markdown)
    if unicode_engine:
        for command, font in used.values():
            file, options = font.fontspec_file_and_options()
            family = command.replace("FIfont", "FIfamily")
            header.append(f"\\newfontfamily{family}{{{file}}}[{options}]")
            header.append(
                f"\\DeclareRobustCommand{{{command}}}[1]{{\\ifmmode\\mbox{{{family} #1}}\\else{{{family} #1}}\\fi}}"
            )
        code = [c for c in code if not (cjk and _cjk.has_cjk(c))]
        if code:
            codes = {ord(ch) for cluster in code for ch in cluster}
            best = max(fonts.monos, key=lambda f: len(codes & f.covers), default=None) if fonts.monos else None
            first = next((f for f in fonts.monos if codes <= f.covers), None)
            chosen = first or best
            if chosen is not None and fonts.monos and chosen is not fonts.monos[0]:
                file, options = chosen.fontspec_file_and_options()
                header.append(f"\\setmonofont{{{file}}}[{options},Scale=MatchLowercase]")
                code_font = chosen.name
            if chosen is not None:
                not_set += [c for c in dict.fromkeys(code) if not all(ord(ch) in chosen.covers for ch in c)]
            elif fonts.known:
                not_set += list(dict.fromkeys(code))
    else:
        for glyph in dict.fromkeys(c for cluster in code for c in cluster):
            latex = _LATEX_UNICODE_REPLACEMENTS.get(glyph)
            if latex is not None and (latex == "" or latex.startswith("\\ensuremath{")):
                header.append(f"\\DeclareUnicodeCharacter{{{ord(glyph):04X}}}{{{latex}}}")
                counts[(glyph, latex or "(nothing: an invisible character)", "code")] += sum(
                    seg.count(glyph) for seg, is_code in _split_code_segments(markdown) if is_code
                )
    if header:
        header.insert(0, "% Written by generation/paper.py for this paper (see _prepare_unicode).")
    return _UnicodeSource(
        text=text, replacements=counts, not_set=list(dict.fromkeys(not_set)),
        header="\n".join(header) + ("\n" if header else ""), code_font=code_font,
    )


# Pandoc's markdown reader requires inline math to have NO whitespace
# immediately after the opening ``$`` or before the closing ``$``.
# When the LLM emits ``$ \beta $`` (with internal spaces) pandoc treats
# the dollars as literal text (escaping them to ``\$``), and ``\beta``
# then runs OUTSIDE math mode, producing "Undefined control sequence".
#
# The regex REQUIRES the content to start as a formula does: a LaTeX command
# (``\beta``, ``\dfrac``), a letter with a sub- or superscript (``a_1``), or a
# symbol and a relation (``$a_1 = $ length``, ``$N = $``). This anchor
# excludes currency prose like ``$ 100 to $ 200``. Prose between two spans
# (``$\alpha$ and $\beta$``) is never read as one: the spans pandoc reads are
# taken first (:func:`_tighten_inline_math`).
# Spaces / tabs (not newlines) are allowed on either side; one of the
# two must be non-empty for the rewrite to be observable.
_INLINE_MATH_TIGHTEN_RE = re.compile(
    r"\$([ \t]*(?:\\[a-zA-Z]|[A-Za-z][_^]|[A-Za-z]\w*[ \t]*[=<>])[^$\n]*?[ \t]*)\$",
)

# The math spans of the paper's markdown as the PDF will have them: pandoc's own
# (``generation/_pandoc.py``) plus the spaced ``$ \beta $`` the tightening above
# turns into one. The unicode rewrite runs before the tightening and has to
# treat that text as the math it becomes. Once tight it is read by pandoc's
# rule, so a digit right after the closing ``$`` ends it as math; the formulas
# typed that way (``$\pm$1 nm``) are rewritten before (``formulas_before_digits``).
_MATH_OR_TIGHTENED_RE = re.compile(
    MATH_SPAN_RE.pattern + r"|(?<!\\)" + _INLINE_MATH_TIGHTEN_RE.pattern + r"(?!\d)",
    re.DOTALL,
)


def _tighten_inline_math(markdown: str) -> str:
    """Normalize ``$  \\command...  $`` to ``$\\command...$`` so pandoc
    parses it as inline math, and so ``$a_1 = $``. Only rewrites when the
    content starts as a formula does — currency-like ``$ 100`` and
    prose-bracketed dollars are left untouched, and so is every span pandoc
    already reads as math (its closing dollar never opens the next one).

    Skips fenced code blocks (``` ... ```) and inline code spans
    (`` ` ... ` ``) so a paper that documents LaTeX-via-markdown can
    show a literal ``$ \\beta $`` example without it being silently
    rewritten in the rendered PDF.
    """
    out: list[str] = []
    for segment, is_math in _split_math_segments(markdown):
        loose = _INLINE_MATH_TIGHTEN_RE.fullmatch(segment) if is_math else None
        out.append("$" + loose.group(1).strip() + "$" if loose else segment)
    return "".join(out)


# Splits markdown into alternating (text, code) segments so a transform
# that should only touch prose can iterate without re-implementing
# fence + backtick tracking. Yields tuples of (segment, is_code).
_FENCED_OR_INLINE_CODE_RE = re.compile(
    # ``` fenced block ``` with optional language tag, OR ` inline ` /
    # `` inline with `backtick` `` (one or two backticks). Non-greedy.
    r"(?P<fence>^```[^\n]*\n.*?^```\s*$)"
    r"|(?P<inline>``[^`\n]*?``|`[^`\n]+?`)",
    re.DOTALL | re.MULTILINE,
)


def _split_code_segments(text: str):
    """Yield (segment, is_code) pairs that, concatenated, reproduce
    ``text`` exactly. ``is_code`` is True for fenced blocks + inline
    spans, False for everything else (prose, headings, math, etc.).
    """
    pos = 0
    for m in _FENCED_OR_INLINE_CODE_RE.finditer(text):
        if m.start() > pos:
            yield text[pos:m.start()], False
        yield m.group(0), True
        pos = m.end()
    if pos < len(text):
        yield text[pos:], False


#: A dollar sign of a formula: not written ``\$``, not before a number (money).
_LEFT_DOLLAR_RE = re.compile(r"(?<!\\)\$(?![ \t]*\d)")


def _split_math_segments(text: str):
    """Yield ``(segment, is_math)`` pairs that, concatenated, reproduce
    ``text`` exactly. A math segment keeps its delimiters and never holds a
    blank line, as in pandoc. Code, fenced or inline, is never math (a ``$``
    in it is a dollar sign), so it is split off first and comes back as text."""
    for segment, is_code in _split_code_segments(text):
        if is_code:
            yield segment, False
            continue
        pos = scan = 0
        while True:
            m = _MATH_OR_TIGHTENED_RE.search(segment, scan)
            if m is None:
                break
            if BLANK_LINE_RE.search(m.group(0)):
                # A paragraph ends inside it, so pandoc reads no math from this
                # opening delimiter; it is text and the search goes on after it.
                scan = m.start() + 1
                continue
            if m.group(0)[-2:-1] in " \t" and MATH_SPAN_RE.match(segment, m.end() - 1):
                # The closing dollar stands after a space and may open the next formula. It does when a dollar without a
                # partner is left behind it: then this formula was never closed, and read as closed it would take the
                # words up to there into math and leave the next one outside it.
                rest = BLANK_LINE_RE.split(segment[m.end():], maxsplit=1)[0]
                if _LEFT_DOLLAR_RE.search(_MATH_OR_TIGHTENED_RE.sub("", rest)):
                    scan = m.start() + 1
                    continue
            if m.start() > pos:
                yield segment[pos:m.start()], False
            yield m.group(0), True
            pos = scan = m.end()
        if pos < len(segment):
            yield segment[pos:], False


def formula_left_open(paragraph: str) -> str:
    """The start of the first formula of ``paragraph`` that does not close, as the PDF would read it: a ``$`` no span
    takes (a ``$`` before a number is money), or a span that opens a brace it does not close. ``""`` when all close."""
    for segment, is_math in _split_math_segments(formulas_before_digits(paragraph)):
        if is_math:
            braces = re.sub(r"\\[\\{}]", "", segment)
            if braces.count("{") != braces.count("}"):
                return segment
        elif not _FENCED_OR_INLINE_CODE_RE.fullmatch(segment):
            left = _LEFT_DOLLAR_RE.search(segment)
            if left:
                return segment[left.start():].split("\n", 1)[0][:60].rstrip()
    return ""


# First top-level ATX heading in the markdown body. Used to lift the
# title out of `# Title` and into a YAML metadata block so pandoc
# populates `\title{}` (and `\maketitle` actually renders it) instead
# of letting the H1 land as a numbered `\section{1 Title}` while
# `\title{}` stays empty — that produces a "Frontier Insight /
# 1 A Lightweight..." double-stacked header in the PDF.
_FIRST_H1_RE = re.compile(r"^# +(.+?)\s*$", re.MULTILINE)

# Existing YAML frontmatter at the top of the file. If the upstream
# already supplied one, we leave it alone (assume it knows what it's
# doing) — overlaying our own block would either duplicate keys or
# silently win in pandoc's metadata merge.
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)

# Captures the body of the first ``## Abstract`` section so it can
# be lifted into YAML metadata and rendered by the template inside a
# proper ``\begin{abstract}...\end{abstract}`` environment instead of
# landing as a numbered ``\section{Abstract}``. The non-greedy
# ``.*?`` plus the lookahead at the next ``##`` (or end of file)
# bounds the capture so it stops at the next H2, not at the end of
# the doc — important because the writer always emits Introduction
# / Methods / Results as further H2 sections.
_ABSTRACT_RE = re.compile(
    r"^##\s+Abstract\s*\n(.*?)(?=^##\s|\Z)",
    re.MULTILINE | re.DOTALL,
)


def _extract_abstract_and_strip(markdown: str) -> tuple[str | None, str]:
    """Find the first ``## Abstract`` block, return ``(abstract, body)``.

    Returns ``(None, markdown)`` when no Abstract heading exists.
    The body returned has the matched heading + body removed so the
    template doesn't render the abstract twice (once via metadata,
    once via the leftover Markdown). Leading blank lines are
    collapsed so the next section doesn't open with a stray gap.
    """
    m = _ABSTRACT_RE.search(markdown)
    if not m:
        return None, markdown
    abstract = m.group(1).strip()
    if not abstract:
        return None, markdown
    start, end = m.span()
    body = markdown[:start] + markdown[end:]
    return abstract, body.lstrip("\n")


# Detects a reference-list line where the title is duplicated:
#   "1. Some Title Of A Paper. Some Title Of A Paper."
# The upstream LLM produces this when the prior-work block it sees
# starts the abstract excerpt with the paper title — it copies the
# "title-then-title" pattern back into the references. Anchored on a
# numbered-list prefix + title-cased sentence to avoid eating
# legitimate doubled phrases in prose. The {15,} floor + Title-case
# start keeps this from misfiring on short repeated tokens like
# "Yes. Yes." in body text.
_DUP_REF_RE = re.compile(
    r"^(\s*\d+\.\s+)([A-Z][^.\n]{15,}\.)\s+\2(?=\s|$)",
    re.MULTILINE,
)


def _extract_title_and_strip(markdown: str) -> tuple[str | None, str]:
    """Find the first ``# H1`` line, return ``(title, body_without_h1)``.

    Returns ``(None, markdown)`` unchanged when:
      - the markdown already begins with a YAML frontmatter block
        (upstream is in charge of metadata; we don't second-guess), or
      - no top-level H1 is found.

    The body returned has the matched H1 line + its trailing newline
    removed, with a single leading-blank-line cleanup so the body
    doesn't start with awkward whitespace after lifting the title.
    """
    if _FRONTMATTER_RE.match(markdown):
        return None, markdown
    m = _FIRST_H1_RE.search(markdown)
    if not m:
        return None, markdown
    title = m.group(1).strip()
    if not title:
        return None, markdown
    start, end = m.span()
    # Consume the line's trailing newline if present so we don't leave
    # a stray blank where the title was.
    if end < len(markdown) and markdown[end] == "\n":
        end += 1
    body = markdown[:start] + markdown[end:]
    return title, body.lstrip("\n")


def _add_metadata_frontmatter(
    body: str,
    title: str,
    abstract: str | None = None,
    keywords: list[str] | tuple[str, ...] = (),
) -> str:
    """Prepend a YAML metadata block carrying the title (and optional
    abstract and keywords).

    Title is JSON-quoted — handles colons, quotes, backslashes, and
    Unicode without bespoke escaping. Abstract uses a YAML literal
    block scalar (``|``) so multi-line content + inline LaTeX math
    pass through to pandoc verbatim; pandoc then parses the indented
    block as markdown so emphasis / math / inline code still render
    inside ``\\begin{abstract}``. Keywords are a JSON list, which YAML
    reads as a list the template joins."""
    lines = [f"title: {json.dumps(title)}"]
    if abstract:
        # YAML literal block scalar: every body line indented by 2
        # spaces. Trailing newlines inside the scalar are preserved,
        # which is fine here — pandoc strips them when rendering
        # ``$abstract$``.
        indented = "\n".join("  " + line for line in abstract.splitlines())
        lines.append(f"abstract: |\n{indented}")
    if keywords:
        lines.append(f"keywords: {json.dumps(list(keywords))}")
    return "---\n" + "\n".join(lines) + "\n---\n\n" + body


def _author_line(output) -> tuple[str, ...]:
    """The configured author, affiliation, contact email and link, in that
    order, each collapsed to one line; unset fields are left out."""
    fields = (output.author, output.affiliation, output.contact_email, output.url)
    return tuple(" ".join(str(v).split()) for v in fields if str(v or "").strip())


def _author_metadata_args(output) -> list[str]:
    """``-M`` flags for the LaTeX templates' author block. Pandoc escapes
    metadata values for LaTeX, while a ``-V`` variable is pasted in raw: an
    ``&`` in an affiliation or a ``_`` in an email would stop the compile."""
    args: list[str] = []
    for key, value in (
        ("fi-author", output.author),
        ("fi-affiliation", output.affiliation),
        ("fi-email", output.contact_email),
        ("fi-url", output.url),
    ):
        value = " ".join(str(value or "").split())
        if value:
            args += ["-M", f"{key}={value}"]
    return args


# pdflatex names the glyph it cannot set: "Unicode character x̄ (U+0304) not set up for use
# with LaTeX". Pandoc passes on XeLaTeX's "Missing character: There is no ᵀ (U+1D40) in font
# ...", a glyph XeLaTeX left off the page while its exit code still said success.
_STOPPED_GLYPH_RE = re.compile(r"Unicode char(?:acter)?[^\n]*?\(U\+([0-9A-Fa-f]{4,6})\)")
_MISSING_GLYPH_RE = re.compile(r"Missing character: There is no .*?\(U\+([0-9A-Fa-f]{4,6})\)")


def listed_further_reading(further: list[dict], paper_md: str, raw_state: dict | None,
                           quest_root: Path | None = None) -> list[dict]:
    """The web pages the paper lists, under References (the ones its text cites) or Further reading, with the Further
    reading FI moved to its supplement (core/supplement.py; ``quest_root`` names the quest).
    With no web page listed the paper has no such section, and the review's record of what an older FI dropped says
    which pages. Used by the poster, so it lists what the paper lists."""
    listed = web_pages_listed(paper_md)
    moved = _supplement.further_labels(quest_root) if quest_root is not None else []
    if moved:
        listed = [*(listed or []), *moved]
    if listed is not None:
        return [w for w in further if w["label"] in listed]
    review = (raw_state or {}).get("review")
    record = review.get("page_limit") if isinstance(review, dict) else None
    gone = record.get("further_reading_dropped") if isinstance(record, dict) else None
    if gone:
        return [w for w in further if w["label"] not in gone]
    return further


def _glyphs_named(log: str, pattern: "re.Pattern[str]") -> list[str]:
    found: list[str] = []
    for m in pattern.finditer(log):
        try:
            ch = chr(int(m.group(1), 16))
        except (ValueError, OverflowError):
            continue
        if ch not in found:
            found.append(ch)
    return found


def _glyphs_pdflatex_stopped_on(log: str) -> list[str]:
    """The glyphs a LaTeX log says it stopped on, once each, in order."""
    return _glyphs_named(log, _STOPPED_GLYPH_RE)


def _glyphs_left_off_the_page(log: str) -> list[str]:
    """The glyphs XeLaTeX had no font for (pandoc's "Missing character" warnings)."""
    return _glyphs_named(log, _MISSING_GLYPH_RE)


def _named(glyphs: list[str], limit: int = 8) -> str:
    return ", ".join(f"{g} (" + "+".join(f"U+{ord(c):04X}" for c in g) + ")" for g in glyphs[:limit]) + (
        f" and {len(glyphs) - limit} more" if len(glyphs) > limit else ""
    )


def page_count(pdf: Path | str) -> int | None:
    """Pages of a PDF, counted the way the page-limit step counts them (every page,
    References included), or ``None`` when the PDF cannot be read."""
    from generation._pdf_measure import measure_pdf

    doc = measure_pdf(pdf)
    return len(doc.pages) if doc is not None else None


RENDER_RECORD = Path(".fi") / "paper_render.json"


def write_render_record(out_dir: Path, record: dict) -> None:
    """Write ``<out_dir>/.fi/paper_render.json``; never raises."""
    try:
        target = Path(out_dir) / RENDER_RECORD
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    except OSError as e:
        _log.warning("paper.pdf: could not write %s (%r)", RENDER_RECORD, e)


def read_render_record(quest_root: Path) -> dict | None:
    """How the quest's ``paper.pdf`` was made: ``{"engine", "typeset", "rc", "reason",
    "pages", "format"}``, or ``None`` when there is no record. ``typeset`` is False
    for a PDF the browser fallback made (it carries a "not typeset" line on page 1)."""
    try:
        data = json.loads((Path(quest_root) / RENDER_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


_ENGINE_NAMES = {"xelatex": "XeLaTeX", "pdflatex": "pdfLaTeX", "tectonic": "Tectonic", "lualatex": "LuaLaTeX"}


def render_line(record: dict | None) -> str:
    """One plain line, for run.log, on how ``paper.pdf`` was made: ``paper.pdf: typeset
    with XeLaTeX, 4 pages``, ``paper.pdf: NOT typeset (no LaTeX found); made by the
    browser, 5 pages``, or ``paper.pdf: not made (<reason>)``."""
    if not record:
        return "paper.pdf: not made (no record of a render)"
    pages = record.get("pages")
    pages_text = f", {pages} page{'' if pages == 1 else 's'}" if pages else ""
    reason = str(record.get("reason") or "no reason recorded")
    engine = str(record.get("engine") or "LaTeX")
    if record.get("typeset") and engine == "html_briefing":
        return f"paper.pdf: made by the browser in the briefing style, as configured{pages_text}"
    if record.get("typeset"):
        return f"paper.pdf: typeset with {_ENGINE_NAMES.get(engine, engine)}{pages_text}"
    if pages:
        return f"paper.pdf: NOT typeset ({reason}); made by the browser{pages_text}"
    return f"paper.pdf: not made ({reason})"


def _dedupe_duplicated_references(markdown: str) -> str:
    """Collapse ``"1. Foo. Foo."`` reference lines to ``"1. Foo."``.

    The upstream LLM produces this duplication when the prior-work
    block fed to the writer starts each excerpt with the paper title
    — it carries the pattern into the References section. Fixing it
    in markdown post-processing is cheaper than retraining the prompt
    and doesn't risk breaking legitimate citations. Anchored on a
    numbered-list prefix to keep matches scoped to reference lines."""
    return _DUP_REF_RE.sub(r"\1\2", markdown)


_log = logging.getLogger("frontier_insight.paper")

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates" / "paper"
# Frontier Insight brand mark — copied next to the pandoc source at
# compile time so the FI house-style templates can \includegraphics it
# as a subtle bottom-left footer mark (matches the slide/poster
# branding). This is the palette-native TEAL monochrome glyph (no dark
# chip), so it sits quietly on a white page next to the teal wordmark.
# Only the FI house templates (generic, whitepaper, report,
# policy_brief, essay) consume it; the venue-mimicking templates
# (iclr, neurips, ieee_access, nature_mi) stay unbranded so they match
# their real-venue formats.
ICON_PNG = REPO_ROOT / "vscode-frontier-insight" / "images" / "fi_glyph_teal.png"


def _copy_brand_icon(out_dir: Path) -> bool:
    """Copy the FI icon into ``out_dir`` as ``fi_icon.png`` so a template
    can reference it relative to the pandoc working directory. Returns
    ``True`` when the icon is in place, ``False`` (no brand mark) if the
    asset is missing or can't be copied — a paper still compiles either
    way because the templates gate the mark behind ``$if(brandfoot)$``."""
    if not ICON_PNG.is_file():
        return False
    try:
        shutil.copyfile(ICON_PNG, out_dir / "fi_icon.png")
        return True
    except OSError:
        return False


def _copy_template_support(template: Path, out_dir: Path) -> None:
    """Copy the style files that sit beside ``template`` (a ``.sty`` the template loads,
    such as the neutral template's ``fi_paper.sty``, or a venue's own) next to the
    pandoc source, where LaTeX looks first, with the ones the neutral templates share."""
    shared = template.parent.parent / "_shared"
    try:
        for sty in [*shared.glob("*.sty"), *template.parent.glob("*.sty")]:
            shutil.copyfile(sty, out_dir / sty.name)
    except OSError as e:
        _log.warning("paper.pdf: could not copy the template's style files (%r)", e)


@dataclass
class _PdfSkipReason:
    """Why ``_compile_pdf`` returned ``None``. Surfaced to the user via
    ``paper_pdf_skipped.md`` so they don't have to grep run.log."""

    code: str          # short stable identifier, e.g. "no_pandoc"
    summary: str       # one-line WARNING text already logged
    how_to_fix: str    # 1-3 sentences pointing at the concrete action


class PaperGenerator:
    def __init__(self, config: Config) -> None:
        self.config = config
        # How the last PDF was made: engine, typeset or not, rc, reason, pages, glyphs.
        self.last_render: dict | None = None
        self._glyphs: list[dict] = []
        self._glyphs_not_set: list[str] = []
        self._code_font: str | None = None
        # The longest one program that makes the PDF may take (``PDF_TRIAL_LIMIT_S`` for a render that is only a trial).
        self.limit_s = PDF_LIMIT_S

    def generate(self, art: QuestArtifacts, out_dir: Path) -> dict[str, Path]:
        kinds = set(self.config.output.kinds)
        result: dict[str, Path] = {}
        out_dir.mkdir(parents=True, exist_ok=True)

        if "paper_md" in kinds and art.paper_md is not None:
            dst = out_dir / "paper.md"
            # FI's fact markers stay in the engine's copy (the next render reads them) and go from the reader's.
            if dst.resolve() != art.paper_md.resolve():
                text = art.paper_md.read_text(encoding="utf-8")
                plain = _paper_facts.for_reader(text)
                if plain == text:
                    shutil.copy2(art.paper_md, dst)
                else:
                    dst.write_text(plain, encoding="utf-8")
            result["paper_md"] = dst
            # The supplement FI sent its own parts to (core/supplement.py) ships with it.
            supplement = art.quest_root / _supplement.FILE
            if supplement.is_file():
                beside = out_dir / _supplement.FILE
                if beside.resolve() != supplement.resolve():
                    beside.parent.mkdir(parents=True, exist_ok=True)
                    beside.write_text(_paper_facts.without_marks(supplement.read_text(encoding="utf-8")), encoding="utf-8")
                    chart = supplement.parent / _setup_flow.FILE  # the chart of the set-up, when the supplement shows it
                    if chart.is_file():
                        shutil.copyfile(chart, beside.parent / chart.name)
                result["supplement_md"] = beside

        # Machine-readable citations: emit the paper's references as BibTeX +
        # CSL-JSON so they drop straight into a reference manager. Reuses the
        # same de-duped reference list the paper / poster / slides cite.
        # Papers are the numbered References; the web pages the paper drew on
        # are Further reading and get their own pair of files.
        literature = (art.raw_state or {}).get("literature") or []
        audience = self.config.output.audience
        cited_md = art.paper_md.read_text(encoding="utf-8") if art.paper_md is not None else ""
        further = build_further_reading(literature, audience=audience)
        # The pages its Further reading lists, in the paper or in its supplement (FI
        # moves the list there). With no list, the
        # review's record of what an older FI dropped says which pages.
        listed_web = listed_further_reading(further, cited_md, art.raw_state, art.quest_root)
        in_references = set(references_web_listed(cited_md))
        further_only = set(further_reading_listed(cited_md) or []) | set(_supplement.further_labels(art.quest_root))
        if further_reading_listed(cited_md) is None and not in_references:
            further_only = {w["label"] for w in listed_web}  # no list to read: the record of what was dropped decides
        for stem, entries in (
            # The sources the paper's References list: the papers its text cites, then the web pages it cites.
            ("references", cited_references(literature, cited_md, audience=audience)
             + [w for w in listed_web if w["label"] in in_references]),
            ("further_reading", [w for w in listed_web if w["label"] in further_only]),
        ):
            if not entries:
                continue
            paper_sub = out_dir / "paper"
            try:
                paper_sub.mkdir(parents=True, exist_ok=True)
                bib = paper_sub / f"{stem}.bib"
                csl = paper_sub / f"{stem}.csl.json"
                bib.write_text(to_bibtex(entries), encoding="utf-8")
                csl.write_text(to_csl_json(entries), encoding="utf-8")
                result[f"{stem}_bib"] = bib
                result[f"{stem}_csl_json"] = csl
            except OSError as e:
                _log.warning("%s export failed: %r", stem, e)

        if art.figures_dir is not None and art.figures_dir.exists():
            dst = out_dir / "figures"
            # resolve() so symlinks / alternate spellings of the same directory
            # don't trigger rmtree-then-copytree on the source.
            same = dst.resolve() == art.figures_dir.resolve()
            if not same:
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(art.figures_dir, dst)
            result["figures_dir"] = dst

        if art.bundle_manifest is not None and art.bundle_manifest.exists():
            dst = out_dir / "paper_bundle_manifest.json"
            if dst.resolve() != art.bundle_manifest.resolve():
                shutil.copy2(art.bundle_manifest, dst)
            result["bundle_manifest"] = dst

        if "paper_pdf" in kinds and art.paper_md is not None:
            # If paper_md wasn't requested, the markdown wasn't copied above.
            # Compile from art.paper_md directly so the PDF doesn't depend on
            # paper_md being in output.kinds.
            pdf_src = result.get("paper_md") or art.paper_md
            pdf, skip_reason = self._compile_pdf(pdf_src, out_dir)
            diag_path = out_dir / "paper_pdf_skipped.md"
            sanitized_src = out_dir / "paper_pdf_source.md"
            if pdf is not None:
                result["paper_pdf"] = pdf
                # Success on this run — remove any stale skip
                # diagnostic from a PREVIOUS failed run. Otherwise the
                # quest dir would report both paper.pdf AND
                # paper_pdf_skipped.md, which is confusing.
                if diag_path.is_file():
                    try:
                        diag_path.unlink()
                    except OSError:
                        pass
            elif skip_reason is not None:
                # PDF compile skipped — KEEP ``paper_pdf_source.md`` on
                # disk. ``_compile_pdf`` writes that file FIRST and then
                # invokes pandoc on it, so on failure it's literally
                # "exactly what pandoc consumed and choked on" — the
                # single most useful artifact for diagnosing the
                # compile error. (A previous version deleted it here,
                # citing staleness vs prior successful runs, but a
                # failed-this-run file is NEVER stale: it was written
                # 2 lines earlier in the same call.)
                # User asked for a PDF, none was produced, AND we know why.
                # Write a single-paragraph diagnostic file in the same
                # directory so the failure is discoverable without grepping
                # run.log. Stale files from a prior failed run get
                # overwritten — the LATEST attempt's reason is what
                # matters to the user.
                diag_path.write_text(
                    _render_pdf_skip_md(skip_reason, self.config),
                    encoding="utf-8",
                )
                result["paper_pdf_skipped"] = diag_path
                # Strict mode: ``output.require_pdf=True`` means "don't
                # silently skip the PDF on this quest." The pre-flight
                # check in ``core/engine.py`` catches missing
                # prerequisites BEFORE LLM calls, but it can't predict
                # timeouts, nonzero LaTeX exits, or a missing output
                # file after the pandoc subprocess returns rc=0. Those
                # failures land here, post-LLM. Raise so the caller
                # surfaces a hard error instead of completing the
                # quest with a paper_pdf_skipped.md file — which is
                # the same contract the pre-flight already enforces.
                if self.config.output.require_pdf:
                    raise RuntimeError(
                        f"[paper] output.require_pdf=True but paper.pdf "
                        f"could not be produced. reason={skip_reason.code}: "
                        f"{skip_reason.summary} See {diag_path} for the "
                        f"how-to-fix breakdown."
                    )
        elif "paper_pdf" not in kinds:
            # ``paper_pdf`` was not requested — clean up any stale
            # diagnostic AND the sanitized-source copy from a previous
            # run that did request it. Keeps the quest dir tidy after
            # a config edit so a user who turns off paper_pdf doesn't
            # see leftover artifacts that look like they were produced
            # by the current run.
            for stale_name in ("paper_pdf_skipped.md", "paper_pdf_source.md"):
                stale = out_dir / stale_name
                if stale.is_file():
                    try:
                        stale.unlink()
                    except OSError:
                        pass

        return result

    def _find_pdf_engine(self) -> tuple[str, str] | None:
        """Back-compat shim. The real lookup lives in
        ``generation/_pdf_engine.py`` as ``find_pdf_engine`` so the
        poster generator can call the same code path without
        instantiating a ``PaperGenerator``. The method form is kept
        because existing tests (and ``core/engine.py`` pre-flight)
        monkeypatch ``PaperGenerator._find_pdf_engine`` directly.

        Forwards ``paper.REPO_ROOT`` through so existing tests that
        ``monkeypatch.setattr(paper_mod, "REPO_ROOT", tmp_path)`` keep
        steering the repo-local tectonic probe at the temp dir.
        """
        return _find_pdf_engine_impl(REPO_ROOT)

    def _try_html_pdf_fallback(
        self, paper_md: Path, out_dir: Path, pandoc_exe: str, *, why: str, rc: int | None = None,
    ) -> Path | None:
        """Last-resort paper.pdf via pandoc → styled HTML → headless browser,
        used when the LaTeX path can't deliver — EITHER no engine was found OR
        a present engine errored on bad LLM-emitted LaTeX. Returns the PDF path
        on success, else ``None``. Gated on ``output.html_pdf_fallback`` plus a
        present Chromium-family browser. ``why`` is woven into the log so it's
        clear in run.log which condition triggered the fallback."""
        if not self.config.output.html_pdf_fallback:
            return None
        from generation._html_pdf import find_html_browser, render_paper_html_pdf

        browser = find_html_browser()
        if browser is None:
            _log.info(
                "paper.pdf: %s, and no Chromium-family browser for the HTML "
                "fallback; skipping with diagnostic", why,
            )
            return None
        _log.info(
            "paper.pdf: %s — using HTML fallback (pandoc + %s headless)",
            why, browser[0],
        )
        pdf, detail = render_paper_html_pdf(
            paper_md, out_dir / "paper.pdf",
            pandoc_path=pandoc_exe, browser=browser, log=_log,
            author_line=_author_line(self.config.output),
            not_typeset=why, timeout_s=self.limit_s,
        )
        if pdf is not None:
            self._note("html_fallback", typeset=False, rc=rc, reason=why)
            return pdf
        _log.warning(
            "paper.pdf: HTML fallback did not produce a PDF (%s)", detail,
        )
        return None

    def _note(self, engine: str, *, typeset: bool, rc: int | None = None, reason: str = "") -> None:
        """Remember how this paper's PDF was made (see :func:`read_render_record`)."""
        self.last_render = {"engine": engine, "typeset": typeset, "rc": rc, "reason": reason}

    def _find_unicode_engine(self, engine: tuple[str, str]) -> tuple[str, str] | None:
        """The Unicode TeX engine to typeset with in place of ``engine`` (XeLaTeX on
        PATH or beside the pdflatex found; tectonic is XeTeX already), or None."""
        return _cjk.find_xelatex(engine)

    @staticmethod
    def _run_pandoc(cmd: list[str], out_dir: Path, timeout_s: int) -> "subprocess.CompletedProcess[str]":
        """The one place pandoc (and the LaTeX engine it starts) runs. A timeout stops
        pandoc, the engine and the engine's own helpers (XeLaTeX's dvipdfmx) together:
        ``subprocess.run`` killed pandoc alone and then waited, with no limit, on output
        the hung engine still held, so a LaTeX loop or a blocked MiKTeX helper hung the
        quest. Output is UTF-8 with replacement: the log of a glyph that stopped LaTeX
        holds that glyph, and the Windows code page cannot decode it."""
        return run_tree(cmd, timeout=timeout_s, cwd=str(out_dir))

    def _compile_pdf(
        self, paper_md: Path, out_dir: Path, *, extra_lines: int = 0, smaller_tables: bool = False,
    ) -> tuple[Path | None, _PdfSkipReason | None]:
        """Make ``out_dir/paper.pdf`` (see :meth:`_compile_pdf_once`) and record
        in ``<out_dir>/.fi/paper_render.json`` how: the engine used, its exit
        code, whether the paper is typeset, and the page count. The record is
        what the quality report reads, so a PDF made by the fallback never
        passes for a typeset one."""
        self.last_render = None
        self._glyphs: list[dict] = []
        self._glyphs_not_set: list[str] = []
        self._code_font: str | None = None
        self._stopped_on: dict[str, str] = {}
        pdf, skip = self._compile_pdf_once(paper_md, out_dir, extra_lines=extra_lines, smaller_tables=smaller_tables)
        if self.last_render is None:
            self._note("none", typeset=False, reason=skip.summary if skip is not None else "no PDF was made")
        record = dict(self.last_render or {})
        record["format"] = self.config.output.paper_format
        record["pages"] = page_count(pdf) if pdf is not None else None
        # Every glyph that is not set as the writer typed it in the text font: its
        # LaTeX form, or the fallback font that sets it; and any glyph nothing here
        # could set (the reason the paper is not typeset).
        record["glyphs_replaced"] = self._glyphs
        record["glyphs_not_set"] = [
            {"glyph": g, "code_point": "+".join(f"U+{ord(c):04X}" for c in g)} for g in self._glyphs_not_set
        ]
        if self._code_font:
            record["code_font"] = self._code_font
        if self._stopped_on:
            record["stopped_on"] = self._stopped_on
        self.last_render = record
        write_render_record(out_dir, record)
        return pdf, skip

    def _what_stopped_it(self, cmd: list[str], out_dir: Path, out_pdf: Path, stderr: str) -> dict[str, str]:
        """What LaTeX stopped on: its own message (``error``) and the ``paragraph`` of the LaTeX source that holds the
        line it names (pandoc writes that source once more; it keeps none from the failed run). ``{}`` when the engine
        named no error."""
        said = re.search(r"^! (.+)$", stderr, re.MULTILINE)
        at = re.search(r"^l\.(\d+)", stderr, re.MULTILINE)
        if said is None:
            return {}
        found = {"error": said.group(1).strip()}
        if at is None:
            return found
        tex = out_dir / "paper_stopped.tex"
        try:
            self._run_pandoc([str(tex) if part == str(out_pdf) else part for part in cmd], out_dir, 60)
            lines = tex.read_text(encoding="utf-8").splitlines()
            n = min(int(at.group(1)), len(lines)) - 1
            while n > 0 and not lines[n].strip():
                n -= 1  # an argument that never closed is noticed at the blank line after its paragraph
            first, last = n, n
            while first > 0 and lines[first - 1].strip():
                first -= 1
            while last + 1 < len(lines) and lines[last + 1].strip():
                last += 1
            found["paragraph"] = "\n".join(lines[first:last + 1])
        except (OSError, UnicodeDecodeError, subprocess.TimeoutExpired) as e:
            _log.info("paper.pdf: the place LaTeX stopped at could not be read (%r)", e)
        finally:
            tex.unlink(missing_ok=True)
        return found

    def compile_for_page_count(
        self, paper_md: Path, scratch: Path,
    ) -> tuple[Path | None, str, dict]:
        """A PDF of ``paper_md`` in ``scratch`` for counting its pages, whatever
        it takes: LaTeX first (after the glyph repair), then the browser render
        when LaTeX still fails, even if ``output.html_pdf_fallback`` is off (the
        page count is only a measurement; the delivered paper follows the
        config). Returns ``(pdf, reason_if_none, record)``; ``record`` says
        which engine made it and whether it is typeset."""
        forced = PaperGenerator(self.config.model_copy(update={
            "output": self.config.output.model_copy(update={"html_pdf_fallback": True}),
        }))
        forced.limit_s = PDF_TRIAL_LIMIT_S
        pdf, skip = forced._compile_pdf(paper_md, scratch)
        return pdf, skip.summary if skip is not None else "", dict(forced.last_render or {})

    def _compile_pdf_once(
        self, paper_md: Path, out_dir: Path, *, extra_lines: int = 0, smaller_tables: bool = False,
    ) -> tuple[Path | None, _PdfSkipReason | None]:
        """Run pandoc + a LaTeX engine over ``paper_md`` to produce
        ``out_dir/paper.pdf``. Returns ``(path, None)`` on success,
        ``(None, reason)`` on any kind of skip — the reason carries
        enough info for ``_render_pdf_skip_md`` to write a useful
        ``paper_pdf_skipped.md`` for the user.

        ``extra_lines`` makes the LaTeX text area that many lines taller;
        the visual check uses it to pull a nearly empty last page back onto
        the page before. ``smaller_tables`` sets every table a size smaller; the
        visual check uses it when text ran over the edge of a column or the page.
        """
        # Wipe any stale ``paper_pdf_source.md`` from a prior run BEFORE
        # we do anything else. The semantic this guarantees: after
        # ``_compile_pdf`` returns, either ``paper_pdf_source.md`` was
        # written by THIS call (so on failure it's the source pandoc
        # consumed and choked on — preserve it for diagnosis) or it
        # doesn't exist at all. A stale prior-run file masquerading as
        # this-run output is the failure mode we're foreclosing.
        stale_src = out_dir / "paper_pdf_source.md"
        if stale_src.is_file():
            try:
                stale_src.unlink()
            except OSError:
                pass

        # Pandoc itself: `subprocess.run` on Windows auto-appends `.exe`
        # to bare executable names via CreateProcess, so resolving via
        # `shutil.which` is mostly defensive (would matter if pandoc
        # ever shipped as a .cmd shim like marp does). We do it for
        # symmetry + so the absolute path lands in any stderr logs.
        pandoc_exe = find_pandoc(REPO_ROOT)
        if pandoc_exe is None:
            msg = "pandoc not found; paper.pdf skipped (paper.md only)"
            _log.warning(msg)
            return None, _PdfSkipReason(
                code="no_pandoc",
                summary=msg,
                how_to_fix=(
                    "Install pandoc and ensure it's on your PATH. Windows: "
                    "winget install --id JohnMacFarlane.Pandoc, or download "
                    "from https://pandoc.org/installing.html. macOS: "
                    "`brew install pandoc`. Linux: your package manager."
                ),
            )

        # Briefing style: render via the HTML/Chromium backend with the
        # Research-Briefing theme, REGARDLESS of LaTeX availability — the
        # user chose this look on purpose, so it wins over the LaTeX path.
        # Falls back to LaTeX below (with a warning) only when pandoc + a
        # browser aren't both present to produce it.
        if self.config.output.paper_style == "briefing":
            from generation._html_pdf import (
                find_html_browser, render_paper_html_pdf, theme_css_path,
            )
            browser = find_html_browser()
            if browser is not None:
                _log.info(
                    "paper.pdf: paper_style=briefing — rendering via HTML "
                    "(pandoc + %s headless)", browser[0],
                )
                pdf, detail = render_paper_html_pdf(
                    paper_md, out_dir / "paper.pdf",
                    pandoc_path=pandoc_exe, browser=browser,
                    css_path=theme_css_path("briefing"), log=_log,
                    author_line=_author_line(self.config.output), timeout_s=self.limit_s,
                )
                if pdf is not None:
                    self._note("html_briefing", typeset=True)
                    return pdf, None
                _log.warning(
                    "paper.pdf: briefing render did not produce a PDF (%s); "
                    "falling back to the LaTeX style", detail,
                )
            else:
                _log.warning(
                    "paper.pdf: paper_style=briefing needs a Chromium-family "
                    "browser (Edge/Chrome/Chromium); none found — falling "
                    "back to the LaTeX style",
                )

        # CRITICAL: pandoc does its OWN PATH lookup for the
        # `--pdf-engine` binary. On corporate Windows boxes the
        # MiKTeX bin dir (`~/AppData/Local/Programs/MiKTeX/miktex/bin/x64/`)
        # often isn't on the Python child's PATH even though MiKTeX
        # is installed. Resolving the engine up-front and passing the
        # full path bypasses pandoc's lookup. Falls back to tectonic
        # (no-admin LaTeX) when pdflatex isn't reachable.
        engine = self._find_pdf_engine()
        if engine is None:
            # No LaTeX engine. Before giving up, try the HTML/Chromium
            # fallback (unless disabled): pandoc renders paper.md into a
            # Computer-Modern-styled HTML page, then a headless system
            # browser prints it to paper.pdf — no LaTeX, no admin install,
            # only the pandoc resolved above + a browser. The look matches
            # the LaTeX `article` output (bundled Latin Modern Roman).
            pdf = self._try_html_pdf_fallback(
                paper_md, out_dir, pandoc_exe, why="no LaTeX engine found",
            )
            if pdf is not None:
                return pdf, None
            msg = (
                "no LaTeX engine found (pdflatex or tectonic), and the "
                "HTML/Chromium fallback was unavailable or disabled; "
                "paper.pdf skipped."
            )
            _log.warning(msg)
            return None, _PdfSkipReason(
                code="no_latex_engine",
                summary=msg,
                how_to_fix=(
                    "Three options. (1) HTML fallback (no admin, no LaTeX): "
                    "ensure `pandoc` and a Chromium-family browser "
                    "(Edge/Chrome/Chromium) are installed and "
                    "`output.html_pdf_fallback` is true (the default). "
                    "(2) No-admin LaTeX: run `python launch.py "
                    "--install-tectonic` from the repo root — a single "
                    "self-bootstrapping binary into `tools/`, auto-detected "
                    "next quest. (3) Standard LaTeX: install MiKTeX "
                    "(Windows) or TeX Live (macOS/Linux) so `pdflatex` "
                    "lands on PATH."
                ),
            )
        engine_name, engine_path = engine

        fmt = self.config.output.paper_format
        template = TEMPLATES_DIR / fmt / "template.tex"
        out_pdf = out_dir / "paper.pdf"
        # A page limit (output.page_limit, or one the topic states) switches
        # the template to its tighter layout and sets the source lists smaller.
        page_limit = resolve_page_limit(self.config)

        try:
            # FI's fact markers are HTML comments: inside math or code pandoc prints them as text.
            md_text = _paper_facts.for_reader(paper_md.read_text(encoding="utf-8"))
        except OSError as e:
            md_text = None
            _log.warning("paper.pdf: could not read paper.md (%r)", e)

        # The engine. A Unicode engine (XeLaTeX) sets every glyph as itself, from a
        # fallback font where the text font lacks it, so a paper is typeset with one
        # whenever one is installed; pdflatex is used only when there is none.
        # Chinese, Japanese or Korean text anywhere in the paper or its author line
        # also needs an installed CJK font (xeCJK); without one, or without XeLaTeX,
        # the HTML render makes the paper. The writer's paper.md is read for it: the
        # lifted title sits in the source's front matter as \u escapes.
        unicode_engine = self._find_unicode_engine(engine)
        cjk_font: str | None = None
        cjk_text = "\n".join([md_text or "", *_author_line(self.config.output)])
        if _cjk.has_cjk(cjk_text):
            cjk_font = _cjk.find_cjk_font(cjk_text) if unicode_engine is not None else None
            if unicode_engine is None or cjk_font is None:
                missing = "XeLaTeX" if unicode_engine is None else "a font for it"
                why = f"paper.md has Chinese, Japanese or Korean text and {missing} was not found"
                pdf = self._try_html_pdf_fallback(paper_md, out_dir, pandoc_exe, why=why)
                if pdf is not None:
                    return pdf, None
                msg = f"{why}; paper.pdf skipped."
                _log.warning(msg)
                return None, _PdfSkipReason(
                    code="cjk_no_xelatex" if unicode_engine is None else "cjk_no_font",
                    summary=msg,
                    how_to_fix=(
                        "pdflatex cannot set Chinese, Japanese or Korean "
                        "characters; FI switches to XeLaTeX with a CJK font "
                        "when both are installed. XeLaTeX comes with MiKTeX "
                        "and TeX Live. Fonts: Windows ships Microsoft "
                        "JhengHei, YaHei, Yu Gothic and Malgun Gothic; on "
                        "Linux install Noto CJK (`sudo apt install "
                        "fonts-noto-cjk`). Or keep `output.html_pdf_fallback: "
                        "true` (the default) with Edge/Chrome/Chromium "
                        "installed, and the paper renders through the browser."
                    ),
                )
        if unicode_engine is not None:
            engine_name, engine_path = unicode_engine
        _log.info(
            "paper.pdf: using pdf-engine=%s at %s%s", engine_name, engine_path,
            f" with CJK font {cjk_font!r}" if cjk_font else "",
        )

        # The source pandoc reads: the glyphs prepared for the engine (see
        # ``_prepare_unicode``: exact LaTeX forms, fallback fonts, code left as
        # written), then the layout fixes below. The user's paper.md is kept as
        # written; the copy lands at ``out_dir/paper_pdf_source.md``.
        # Default to "no title lifted" so the OSError fallback below
        # (which skips the title-extraction code path entirely) still
        # has a defined name when the cmd builder consults it for the
        # shift-heading-level decision.
        title: str | None = None
        unicode_header = ""
        try:
            if md_text is None:
                raise OSError("paper.md could not be read")
            prepared = _prepare_unicode(
                formulas_before_digits(literal_angle_brackets(md_text)),
                fonts=find_fonts(engine_path) if unicode_engine is not None else None,
                cjk=cjk_font is not None,
            )
            self._glyphs = prepared.record()
            self._code_font = prepared.code_font
            if prepared.not_set:
                # No font here and no exact LaTeX form: typesetting would drop or
                # change these glyphs, so the paper is made by the browser and marked.
                why = (
                    f"no font here sets {_named(prepared.not_set)}, and LaTeX has no exact form "
                    f"for {'it' if len(prepared.not_set) == 1 else 'them'}"
                )
                _log.warning("paper.pdf: %s; the paper is not typeset", why)
                self._glyphs_not_set = list(prepared.not_set)
                pdf = self._try_html_pdf_fallback(paper_md, out_dir, pandoc_exe, why=why)
                if pdf is not None:
                    return pdf, None
                self._note("none", typeset=False, reason=why)
                return None, _PdfSkipReason(
                    code="glyph_not_set",
                    summary=f"{why}; paper.pdf skipped.",
                    how_to_fix=(
                        "Install a font that has these characters (DejaVu and Noto cover most "
                        "scripts and symbols), or keep `output.html_pdf_fallback: true` (the "
                        "default) with Edge/Chrome/Chromium installed, and the paper renders "
                        "through the browser, marked as not typeset."
                    ),
                )
            unicode_header = prepared.header
            sanitized_md = prepared.text
            if prepared.replacements:
                _log.info(
                    "paper.pdf: %d glyph(s) set by their LaTeX form or a fallback font "
                    "(listed in .fi/paper_render.json)", sum(prepared.replacements.values()),
                )
            # Tighten ``$ \beta $`` → ``$\beta$`` so pandoc parses it
            # as inline math instead of treating the dollars as
            # literal text (the latter produced "Missing $" /
            # "Undefined control sequence" errors on quests whose LLM
            # emitted math with whitespace inside the delimiters).
            sanitized_md = _tighten_inline_math(sanitized_md)
            # The template numbers figures, so the writer's "**Figure 2.**"
            # would print as "Figure 2: Figure 2.".
            # A paper saved before the engine did this still has figures run into a paragraph.
            sanitized_md, _ = figures_in_own_paragraph(sanitized_md)
            sanitized_md = numbers_off_figure_captions(sanitized_md)
            # The template numbers the sections, so the writer's "## 1. Introduction"
            # would print as "1 1. Introduction".
            sanitized_md = strip_heading_numbers(sanitized_md)
            # Pandoc gives a caption only to an image that is a paragraph of its
            # own, so figures written one under the other lost theirs.
            sanitized_md = blank_lines_around_figures(sanitized_md)
            # A table right under its caption line would be read as more text
            # of the caption's paragraph and print as raw pipes.
            from generation._tables import (
                TWO_COLUMN_FORMATS,
                blank_line_before_tables,
                caption_with_its_table,
                fit_tables_to_column,
            )

            sanitized_md = caption_with_its_table(blank_line_before_tables(sanitized_md))
            # A table wider than its column wraps its cells inside it (widths
            # from its text) instead of running over the next column.
            sanitized_md = fit_tables_to_column(
                sanitized_md, two_column=self.config.output.paper_format in TWO_COLUMN_FORMATS,
                smaller=smaller_tables,
            )
            # Lift the first `# H1` to YAML frontmatter so `\title{}`
            # in the template gets populated. Without this, pandoc
            # leaves `\title{}` empty and re-emits the H1 as a
            # numbered `\section{}` — producing a
            # "Frontier Insight" + "1 A Lightweight ..." stacked
            # header in the PDF.
            title, sanitized_md = _extract_title_and_strip(sanitized_md)
            # Lift `## Abstract` body to YAML metadata so the template
            # can wrap it in `\begin{abstract}…\end{abstract}` instead
            # of letting it land as `\section{Abstract}` (numbered "1
            # Abstract", which looks unprofessional next to real venue
            # rendering). Only meaningful when we also have a title —
            # without a title the article-class \maketitle has nothing
            # to attach the abstract to.
            abstract: str | None = None
            if title is not None:
                # The keywords line sits under the abstract, which would
                # otherwise carry it into the abstract block.
                keywords, sanitized_md = extract_keywords(sanitized_md)
                abstract, sanitized_md = _extract_abstract_and_strip(sanitized_md)
                sanitized_md = _add_metadata_frontmatter(
                    sanitized_md, title, abstract=abstract, keywords=keywords,
                )
                _log.info(
                    "paper.pdf: lifted H1 title%s into frontmatter",
                    " + abstract" if abstract else "",
                )
            # Collapse "Foo. Foo." reference-line duplications the
            # LLM emits when the prior-work excerpt starts with the
            # paper title.
            sanitized_md = _dedupe_duplicated_references(sanitized_md)
            # A figure is a LaTeX float: the engine may hold it back to a
            # later page. The reference list ends the paper's body, so a
            # figure held past it printed among the references instead of
            # beside the text discussing it. The barrier makes LaTeX place
            # every figure still waiting before that list starts.
            sanitized_md = float_barrier_before_references(sanitized_md)
            # With a page limit the References and Further reading lists are
            # set smaller. The LaTeX for it goes into this copy only; paper.md
            # stays as the writer and the engine left it.
            if page_limit is not None:
                sanitized_md = small_source_lists(sanitized_md)
            # Each figure's paper copy (figures/paper/<stem>.pdf: drawn at the text width with body-sized text, as
            # vector) in place of its PNG; paper.md and the HTML render keep the PNGs.
            from generation._paper_figures import prefer_paper_figures

            sanitized_md, n_paper_figures = prefer_paper_figures(
                sanitized_md, out_dir, two_column=self.config.output.paper_format in TWO_COLUMN_FORMATS,
            )
            if n_paper_figures:
                _log.info("paper.pdf: %d figure(s) set from their paper copies (figures/paper/*.pdf)", n_paper_figures)
            sanitized_path = out_dir / "paper_pdf_source.md"
            sanitized_path.write_text(sanitized_md, encoding="utf-8")
            pandoc_input = sanitized_path
        except OSError as e:
            _log.warning(
                "paper.pdf: could not pre-process paper.md (%r); "
                "falling back to original — pdflatex may fail on "
                "Unicode glyphs.", e,
            )
            pandoc_input = paper_md

        cmd: list[str] = [
            pandoc_exe,
            str(pandoc_input),
            "-o", str(out_pdf),
            f"--pdf-engine={engine_path}",
            "--standalone",
            # The markdown dialect both renderers read the paper in —
            # lists without a preceding blank line, autolinked bare
            # URLs, and ``\(x\)`` / ``\[x\]`` as math alongside
            # ``$x$``. Defined once in ``generation/_pandoc.py`` so the
            # LaTeX path and the HTML fallback cannot drift into
            # disagreeing about what the writer's text means; the
            # reasoning for each extension lives there.
            f"--from={MARKDOWN_READER}",
            # The first H1 is lifted into the YAML title above, so the
            # remaining H2/H3/... headings should shift up one level —
            # otherwise an article-class document numbers them as
            # "0.1 Abstract / 0.2 Introduction" (subsections of an
            # implicit section 0) instead of "1 Abstract / 2
            # Introduction". Only applied when we actually lifted a
            # title; without the shift, a paper whose author intended
            # H1=section, H2=subsection would get mangled.
        ]
        if title is not None:
            cmd.append("--shift-heading-level-by=-1")
        # Copy the FI icon next to the source and flip the template's
        # ``brandfoot`` switch so the house-style templates render a
        # subtle footer corner mark + cover icon. Gated on a successful
        # copy: if the asset is missing the variable stays unset and the
        # template's ``$if(brandfoot)$`` blocks no-op, so the paper still
        # compiles unbranded rather than failing on a missing image.
        if _copy_brand_icon(out_dir):
            cmd.extend(["-V", "brandfoot=true"])
        cmd.extend(_author_metadata_args(self.config.output))
        if cjk_font:
            cmd.extend(["-V", f"fi-cjk-font={cjk_font}"])
        if extra_lines > 0:
            cmd.extend(["-V", f"fi-extra-lines={int(extra_lines)}"])
        if page_limit is not None:
            cmd.extend(["-V", "fi-tight=true"])
        # The fallback fonts, the code font, or (pdflatex) the code's glyphs: the
        # templates read fi_unicode.tex when fi-unicode is set.
        unicode_file = out_dir / "fi_unicode.tex"
        if unicode_header:
            try:
                unicode_file.write_text(unicode_header, encoding="utf-8")
                cmd.extend(["-V", "fi-unicode=true"])
            except OSError as e:
                _log.warning("paper.pdf: could not write %s (%r)", unicode_file.name, e)
        elif unicode_file.is_file():
            try:
                unicode_file.unlink()
            except OSError:
                pass
        if template.exists():
            _copy_template_support(template, out_dir)
            cmd.extend(["--template", str(template)])
        else:
            _log.info(
                "no template at %s; using pandoc default (paper_format=%s)",
                template, fmt,
            )

        # Covers a first compile, which downloads CTAN packages (~30 s, longer on a slow network), and a machine whose
        # cores are all busy; only a hung engine reaches it.
        minutes = self.limit_s // 60
        try:
            r = self._run_pandoc(cmd, out_dir, self.limit_s)
        except FileNotFoundError:
            msg = "pandoc invocation failed; paper.pdf skipped"
            _log.warning(msg)
            return None, _PdfSkipReason(
                code="pandoc_invocation_failed",
                summary=msg,
                how_to_fix=(
                    "`shutil.which('pandoc')` found pandoc but `subprocess.run` "
                    "could not invoke it. Likely a PATH disagreement between "
                    "the shell that resolved the binary and the Python child "
                    "process that tried to spawn it. Reopen the terminal "
                    "after installing pandoc so the Python session inherits "
                    "the updated PATH. (FI does not consult a separate "
                    "`PANDOC_PATH` env var; only `shutil.which('pandoc')` is "
                    "used to locate the binary.)"
                ),
            )
        except subprocess.TimeoutExpired:
            # The engine and everything it started are stopped (``_run_pandoc``). The
            # paper is then made by the browser, marked not typeset, like any other
            # LaTeX failure, so a hung engine still leaves a paper and a page count.
            why = f"{engine_name} did not finish within {minutes} min"
            _log.warning("paper.pdf: %s; the paper is not typeset", why)
            pdf = self._try_html_pdf_fallback(paper_md, out_dir, pandoc_exe, why=why)
            if pdf is not None:
                return pdf, None
            msg = f"{engine_name} timeout (>{minutes} min); paper.pdf skipped"
            _log.warning(msg)
            self._note("none", typeset=False, reason=why)
            return None, _PdfSkipReason(
                code=f"{engine_name}_timeout",
                summary=msg,
                how_to_fix=(
                    f"The {engine_name} compile took longer than "
                    f"{minutes} minutes; a paper usually takes seconds. The "
                    f"LaTeX engine was stuck (a window waiting for an answer, "
                    f"a download that never ended) or the computer was "
                    f"overloaded. Try again as below once the computer is free."
                ),
            )

        # XeLaTeX leaves a glyph no font has off the page and still exits 0; pandoc
        # names each one. Such a paper is missing a character, so it is not passed
        # as typeset: the browser makes it (marked), or it is skipped.
        left_off = _glyphs_left_off_the_page(r.stderr or "") if r.returncode == 0 else []
        if left_off:
            why = f"{engine_name} had no font for {_named(left_off)}, which it would have left off the page"
            _log.warning("paper.pdf: %s; the paper is not typeset", why)
            self._glyphs_not_set = left_off
            try:
                out_pdf.unlink()
            except OSError:
                pass
            pdf = self._try_html_pdf_fallback(paper_md, out_dir, pandoc_exe, why=why, rc=0)
            if pdf is not None:
                return pdf, None
            self._note("none", typeset=False, rc=0, reason=why)
            return None, _PdfSkipReason(
                code="glyph_not_set", summary=f"{why}; paper.pdf skipped.",
                how_to_fix=(
                    "Install a font that has these characters (DejaVu and Noto cover most "
                    "scripts and symbols), or keep `output.html_pdf_fallback: true` (the "
                    "default) with Edge/Chrome/Chromium installed."
                ),
            )
        if r.returncode != 0:
            stderr_tail = r.stderr[-500:] if r.stderr else "(empty stderr)"
            msg = (
                f"{engine_name} rc={r.returncode} format={fmt}; "
                f"paper.pdf skipped. stderr_tail={stderr_tail}"
            )
            _log.warning(msg)
            self._stopped_on = self._what_stopped_it(cmd, out_dir, out_pdf, r.stderr or "")
            stuck = _glyphs_pdflatex_stopped_on(r.stderr or "")
            if stuck:
                # pdflatex has no form for a glyph the maps do not know. It is never
                # replaced by another letter: the paper is made by the browser, marked.
                self._glyphs_not_set = stuck
                _log.warning(
                    "paper.pdf: %s cannot set %s; the paper is not typeset", engine_name, _named(stuck),
                )
            # The LaTeX engine is present but ERRORED — almost always on
            # something the LLM emitted that pandoc translated into broken
            # LaTeX (a bare \command in text mode, an unsupported glyph).
            # Rather than skip outright, try the browser path: it doesn't
            # go through LaTeX, so the same paper.md usually renders fine.
            # A produced PDF beats a diagnostic-only skip for the default
            # experience; the warning above keeps the LaTeX error in run.log.
            why = f"{engine_name} errored (rc={r.returncode})" + (
                f" on {_named(stuck)}, which it has no form for" if stuck else ""
            )
            pdf = self._try_html_pdf_fallback(paper_md, out_dir, pandoc_exe, why=why, rc=r.returncode)
            if pdf is not None:
                return pdf, None
            self._note("none", typeset=False, rc=r.returncode, reason=why)
            return None, _PdfSkipReason(
                code=f"{engine_name}_rc_{r.returncode}",
                summary=(
                    f"{engine_name} exited with rc={r.returncode} when "
                    f"compiling paper.md with paper_format={fmt!r}."
                ),
                how_to_fix=(
                    f"The LaTeX engine errored. Common causes: a malformed "
                    f"LaTeX template, an unsupported character in paper.md, "
                    f"or a missing CTAN package on the first-ever compile. "
                    f"stderr tail (last 500 chars):\n\n```\n{stderr_tail}\n```\n\n"
                    f"The exact markdown pandoc consumed is preserved at "
                    f"`paper_pdf_source.md` (post-Unicode-sanitization, "
                    f"post-frontmatter-lift). The ``l.N`` line numbers in "
                    f"the stderr above index into pandoc's intermediate "
                    f".tex (which pandoc deletes on exit) — not into "
                    f"`paper_pdf_source.md` directly. To recover the .tex "
                    f"for inspection, run:\n\n"
                    f"```\n"
                    f"pandoc paper_pdf_source.md -o paper.tex --standalone "
                    f"--template templates/paper/{fmt}/template.tex\n"
                    f"```\n\n"
                    f"Then look at the quoted ``l.N`` of `paper.tex`. Once "
                    f"the bad construct is identified, patch either "
                    f"`templates/paper/{fmt}/template.tex` (template bug) "
                    f"or `paper.md` (LLM emitted something pandoc translated "
                    f"into broken LaTeX)."
                ),
            )
        if not out_pdf.exists():
            why = f"{engine_name} exited 0 but wrote no PDF"
            _log.warning("paper.pdf: %s; the paper is not typeset", why)
            pdf = self._try_html_pdf_fallback(paper_md, out_dir, pandoc_exe, why=why, rc=0)
            if pdf is not None:
                return pdf, None
            msg = (
                f"{engine_name} rc=0 but {out_pdf.name} not on disk; "
                f"paper.pdf skipped."
            )
            _log.warning(msg)
            self._note("none", typeset=False, rc=0, reason=why)
            return None, _PdfSkipReason(
                code="output_missing_after_success",
                summary=msg,
                how_to_fix=(
                    f"{engine_name} reported success but didn't write the "
                    f"output file. This is rare — usually a permissions "
                    f"issue on the output directory. Check `{out_dir}` is "
                    f"writable and re-run."
                ),
            )
        self._note(engine_name, typeset=True, rc=0)
        return out_pdf, None


# The two source lists the engine appends to every paper, at any heading level.
_SMALL_LIST_HEADING_RE = re.compile(
    r"^(#{1,6})[ \t]*(?:references|further[ \t]+reading)[ \t]*$", re.IGNORECASE | re.MULTILINE,
)
_ANY_MD_HEADING_RE = re.compile(r"^(#{1,6})[ \t]", re.MULTILINE)
_SMALL_BEGIN = "```{=latex}\n\\begingroup\\small\n```"
_SMALL_END = "```{=latex}\n\\endgroup\n```"


def small_source_lists(markdown: str) -> str:
    """``markdown`` with the body of its References and Further reading
    sections set a size smaller: each body is wrapped in raw-LaTeX
    ``\\begingroup\\small`` … ``\\endgroup`` blocks, which pandoc passes
    through to LaTeX. A section runs from its heading to the next heading of
    the same or a higher level; the heading keeps its size. For the PDF
    source of a paper with a page limit only."""
    out: list[str] = []
    pos = 0
    for m in _SMALL_LIST_HEADING_RE.finditer(markdown):
        if m.start() < pos:
            continue
        level = len(m.group(1))
        end = next(
            (h.start() for h in _ANY_MD_HEADING_RE.finditer(markdown, m.end()) if len(h.group(1)) <= level),
            len(markdown),
        )
        body = markdown[m.end():end].strip("\n")
        out.append(markdown[pos:m.end()])
        if body.strip():
            out.append(f"\n\n{_SMALL_BEGIN}\n\n{body}\n\n{_SMALL_END}\n\n")
        else:
            out.append(markdown[m.end():end])
        pos = end
    out.append(markdown[pos:])
    return "".join(out)


# Raw LaTeX calling the barrier the paper templates define. Pandoc passes a
# ``{=latex}`` block straight through to the LaTeX writer, which is the only
# renderer that ever sees it: the browser paths (``_try_html_pdf_fallback``
# and ``paper_style: briefing``) render ``paper.md`` itself, not this
# sanitized copy. They need no barrier anyway — a browser lays figures out
# in document order, with no float to hold back.
_FLOAT_BARRIER_LATEX = "```{=latex}\n\\FIfloatbarrier\n```"


def float_barrier_before_references(markdown: str) -> str:
    """``markdown`` with a float barrier immediately before the first
    References / Further reading heading.

    A figure is a LaTeX float, so the engine is free to hold it back to a
    later page. The reference list ends the paper's body, so a figure held
    past it printed among the references — a figure rendered after the
    References section, which is what a reader notices first. The barrier
    makes LaTeX place every figure still waiting before the list starts.

    With no figure waiting the barrier expands to nothing, so a paper whose
    figures already sit beside their text keeps its exact layout — this
    pins the bad case without moving the good one.

    The heading is matched at any level and either spelling, case
    insensitively, by the same pattern :func:`small_source_lists` uses. For
    the PDF source only; ``paper.md`` keeps the writer's text as written.
    """
    m = _SMALL_LIST_HEADING_RE.search(markdown)
    if m is None:
        return markdown
    return markdown[:m.start()] + _FLOAT_BARRIER_LATEX + "\n\n" + markdown[m.start():]


def _render_pdf_skip_md(reason: _PdfSkipReason, config: Config) -> str:
    """Render a ``paper_pdf_skipped.md`` diagnostic file. The user sees
    this file next to ``paper.md`` when the PDF couldn't be produced;
    it tells them what failed and how to fix it without having to grep
    ``run.log`` or read the engine source."""
    return (
        f"# paper.pdf was requested but not produced\n\n"
        f"Your `output.kinds` included `paper_pdf` "
        f"(`paper_format: {config.output.paper_format}`), "
        f"but the paper generator couldn't compile a PDF.\n\n"
        f"## What happened\n\n"
        f"**Reason code:** `{reason.code}`\n\n"
        f"{reason.summary}\n\n"
        f"## How to fix it\n\n"
        f"{reason.how_to_fix}\n\n"
        f"## After fixing\n\n"
        f"To compile just the PDF for this quest (without re-running the "
        f"whole LLM loop), run the following from the repo root. It "
        f"mirrors how `launch.py` invokes the generator on a successful "
        f"run (see `launch.py:_run_generators`).\n\n"
        f"```python\n"
        f"from pathlib import Path\n"
        f"from core.config import Config\n"
        f"from core.engine import QuestArtifacts\n"
        f"from generation.paper import PaperGenerator\n"
        f"\n"
        f"# Replace with the actual quest dir path:\n"
        f"quest_root = Path('outputs/<your_quest_id>').resolve()\n"
        f"cfg = Config.from_yaml(quest_root / 'config.yaml')\n"
        f"art = QuestArtifacts(\n"
        f"    quest_id=quest_root.name,\n"
        f"    quest_root=quest_root,\n"
        f"    paper_md=quest_root / 'paper' / 'paper.md',\n"
        f"    figures_dir=quest_root / 'figures',\n"
        f"    bundle_manifest=None,\n"
        f")\n"
        f"# `art.quest_root` is the same target launch.py passes — the\n"
        f"# generator writes `paper.pdf` (and any other output\n"
        f"# kinds you've configured) under this directory.\n"
        f"PaperGenerator(cfg).generate(art, art.quest_root)\n"
        f"```\n\n"
        f"This file is auto-deleted on the next successful PDF compile.\n"
    )
