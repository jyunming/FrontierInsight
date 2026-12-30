"""Slide deck generator.

Runs only when ``config.output.kinds`` contains ``"slides"`` AND the
quest produced a ``paper.md``. When those gates pass, three render
targets are attempted, each best-effort and independently skipped
if its CLI isn't installed:

1. LLM call: compress ``paper.md`` into Marp markdown (8-12 slides) →
   ``slides.md``. Produced whenever the slides kind is enabled — the
   source of truth for the other two targets.
2. ``marp slides.md -o slides.{html,pdf}`` — produced when the Marp
   CLI is on PATH.
3. ``slides.pptx`` — rendered in-process by ``generation/_pptx_slides.py``
   with python-pptx, applying the same ``fi.css`` design language as the
   HTML/PDF deck. Real PowerPoint the user can open and edit in Office /
   Google Slides / Keynote, satisfying the common "I want an actual
   presentation, not a markdown file" use case.

   Unlike (2) this target has NO external dependency, so it always
   renders. It replaced a ``pandoc slides.md -o slides.pptx`` shell-out,
   which needed pandoc on PATH — exactly what a locked-down host lacks —
   and produced an unthemed plain-white deck that looked nothing like its
   HTML sibling.

The Marp YAML frontmatter at the top of slides.md is harmless to
pandoc (it consumes the leading `---\\nmarp: true\\n...\\n---` block as
document metadata) and slide breaks come from the standalone `---`
horizontal rules between slides — same as Marp uses.

When marp can't render (CLI absent, non-zero rc, timeout, or chromium
dependency missing on a fresh install) the generator writes a
``slides_skipped.md`` diagnostic next to ``slides.md`` so the user
discovers the skip without grepping ``run.log``. Mirrors the
``paper_pdf_skipped.md`` UX from #55 and the
``poster_pdf_skipped.md`` UX from #145. The diagnostic covers BOTH
marp render targets (slides.html + slides.pdf) with a single file
because they share the same engine — splitting into two diagnostics
would just duplicate the same install recipe.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import string
from pathlib import Path

from core import paper_facts as _paper_facts
from generation._figure_captions import PAPER_FIGURE_RE, without_number
from core.config import Config
from core.proc_tree import AsyncProcessTree
from core.engine import (
    QuestArtifacts,
    cited_references,
    render_references_marp_slide,
)
from core.provider import (
    LLMClient,
    quest_run_log,
    ProxySupervisor,
    PROXY_PROVIDERS,
    append_cost_row,
    model_for_node,
    resolve_endpoint_async,
)
from generation._marp import find_marp
from generation._pandoc import MATH_SPAN_RE
from generation._paper_context import asked, note_prompt_fit, paper_and_claims
from generation._paper_figures import log_taken, paper_figure_set, take_out_unchecked
from generation._pptx_slides import render_marp_to_pptx
from generation._reply_text import without_unopened_end_tags
from generation._skip_md import render_skip_md

_log = logging.getLogger("frontier_insight.slides")

PROMPT_PATH = Path(__file__).resolve().parent.parent / "agents" / "slides.md"
REDO_PROMPT_PATH = Path(__file__).resolve().parent.parent / "agents" / "slides_redo.md"
# Custom Marp theme (a polished look layered on the default). Passed to the
# Marp CLI with --theme; the deck's `theme: fi` front-matter selects it.
THEME_PATH = Path(__file__).resolve().parent.parent / "templates" / "slides" / "fi.css"
# Marp's own setting is to draw every sign on the emoji list as a picture it loads from the internet: a two-way arrow
# in a sentence came out as a picture of its own, and ":100:" inside a ratio as another. Here a sign is a letter.
MARP_SETTINGS_PATH = THEME_PATH.with_name("marp.json")

# Marp's stderr signature when its bundled chromium dependency is
# missing on a fresh install (puppeteer downloads chromium on first
# run; on locked-down corporate hosts the download fails and the
# subsequent PDF render fails too). Surfacing this as a distinct
# reason code lets the user discover the fix (run marp once manually
# to trigger the download, or set ``PUPPETEER_EXECUTABLE_PATH``)
# without having to read the marp stderr blob in run.log.
#
# Phrases are checked case-insensitively as substrings. Keep them
# SPECIFIC enough not to match unrelated node stack traces — a bare
# token like "puppeteer" routinely shows up in module paths and
# would route generic render failures to the wrong how-to-fix text.
_CHROMIUM_SIGNATURES: tuple[str, ...] = (
    "could not find chromium",
    "could not find chrome",
    "chromium revision",
    "failed to launch the browser",
    "no usable sandbox",
    "failed to download chromium",
)


def _figure_list(figures: list[str], paper_numbers: dict[str, int], paper_md: str) -> str:
    """The figures the model may use, one per line. A figure FI recorded the drawing calls of is listed under the paper's
    number and with the paper's caption, so the slide says what the paper says of it; any other is listed by its file."""
    lines = []
    for name in figures:
        line = f"- figures/{name}"
        caption = _paper_caption(paper_md, name) if name in paper_numbers else ""
        if caption:
            line += f": Figure {paper_numbers[name]}. {caption}"
        lines.append(line)
    return "\n".join(lines) or "(none)"


def _paper_caption(paper_md: str, name: str) -> str:
    """The caption the paper gives the figure file ``name``, without "Figure N."; empty when it has none."""
    for m in PAPER_FIGURE_RE.finditer(paper_md):
        if m.group("name") == name:
            return " ".join(without_number(m.group("alt")).replace("**", "").split())
    return ""


_IMAGE_LINE_RE = re.compile(r"^(?P<lead>[ 	]*)!\[(?P<alt>[^\]]*)\]\((?:\./)?figures/(?P<name>[^)\s]+)\)[ 	]*$")
_CAPTION_LINE_RE = re.compile(r"^[ 	]*(?:\*\*|\*|_)?[ 	]*(?:figure|fig\.?)[ 	]*(?P<n>\d+)[ 	]*[.:]", re.IGNORECASE)
_MARP_HINT_RE = re.compile(r"^(?:bg|fit|contain|cover|left|right|center|blur|\w+:\S+|\d+%?)$")


def _with_paper_captions(content: str, paper_numbers: dict[str, int], paper_md: str,
                        held: dict[str, str] | None = None) -> str:
    """``content`` with the caption of each figure of the paper's list (one FI recorded the calls of) replaced by the
    paper's: the alt text of its image when the model wrote words there, and a caption line under it that opens with
    "Figure N". Nothing changes for a deck with no such figure. With ``held``, a caption line put in is written as a token and
    its text is added to ``held`` (token -> line), so that the caption, which is FI's, is not read as the model's text."""
    if not paper_numbers:
        return content
    lines = content.split("\n")
    for i, line in enumerate(lines):
        m = _IMAGE_LINE_RE.match(line)
        if not m or m.group("name") not in paper_numbers:
            continue
        name, number = m.group("name"), paper_numbers[m.group("name")]
        caption = _paper_caption(paper_md, name)
        if not caption:
            continue
        alt = m.group("alt").strip()
        if alt and not all(_MARP_HINT_RE.match(w) for w in alt.split()):
            lines[i] = f"{m.group('lead')}![{caption.replace('[', '(').replace(']', ')')}](figures/{name})"
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        under = _CAPTION_LINE_RE.match(lines[j]) if j < len(lines) else None
        if under and int(under.group("n")) == number:
            line = f"**Figure {number}.** {caption}"
            if held is None:
                lines[j] = line
            else:
                lines[j] = f"FICAPTIONHOLD{len(held)}END"
                held[lines[j]] = line
    return "\n".join(lines)


class SlideGenerator:
    def __init__(self, config: Config) -> None:
        self.config = config

    async def generate(
        self,
        art: QuestArtifacts,
        out_dir: Path,
        *,
        supervisor: ProxySupervisor | None = None,
        feedback: str = "",
        keep_deck: bool = False,
    ) -> dict[str, Path]:
        # ``feedback`` is what a visual check of the previous deck found. When it
        # carries the findings (``Feedback.findings``) and a deck exists, only the
        # slides they name are written again (:meth:`_redo_flagged`); every other
        # slide is kept byte for byte. ``keep_deck``: render the slides.md that is
        # there without asking the model (a redone slide was put back).
        # Cleanup gate: if "slides" is no longer in output.kinds (user
        # removed it from their YAML between runs), remove any stale
        # ``slides_skipped.md`` left over from a prior run. Mirrors
        # PaperGenerator's cleanup when paper_pdf is dropped from
        # kinds. Without this, the stale diagnostic persists forever
        # after the user opts out.
        if "slides" not in self.config.output.kinds:
            stale = out_dir / "slides_skipped.md"
            if stale.is_file():
                try:
                    stale.unlink()
                except OSError:
                    pass
            return {}
        if art.paper_md is None:
            return {}

        if keep_deck and (out_dir / "slides.md").is_file():
            slides_md = out_dir / "slides.md"
        elif getattr(feedback, "findings", None) and (out_dir / "slides.md").is_file():
            slides_md = await self._redo_flagged(art, out_dir, feedback, supervisor=supervisor)
        else:
            slides_md = await self._author_marp(art, out_dir, supervisor=supervisor, feedback=feedback)
        _take_out_marks_note(slides_md)
        result: dict[str, Path] = {"slides_md": slides_md}
        diag_path = out_dir / "slides_skipped.md"
        # Will be set to a (reason_code, summary, how_to_fix) triple
        # the first time a marp invocation fails. We only write ONE
        # diagnostic per quest covering html + pdf together — they
        # share the marp engine, so duplicate diagnostics would just
        # repeat the same install recipe twice.
        marp_skip: tuple[str, str, str] | None = None

        # Marp branch: HTML + PDF rendering. Use shutil.which's resolved
        # path so Windows `.cmd`/`.bat` shims work — `asyncio.create_
        # subprocess_exec` doesn't apply Windows PATHEXT, so spawning
        # bare "marp" fails on systems where marp lives as marp.CMD.
        marp_exe = find_marp()
        # Security gate for --allow-local-files (see the flag's comment in
        # the render call below). That flag lets Marp read ANY local file
        # the deck references; since slides.md is LLM-authored and the repo
        # now loads .env secrets, refuse to run Marp when the deck points at
        # anything other than our own figures/, a remote URL, or a data URI.
        unsafe_refs = _disallowed_local_image_refs(slides_md)
        if marp_exe is None:
            msg = "marp CLI not found; slides.html/.pdf skipped"
            _log.warning(msg)
            marp_skip = (
                "no_marp",
                msg,
                _MARP_INSTALL_RECIPE,
            )
        elif unsafe_refs:
            preview = ", ".join(unsafe_refs[:5])
            msg = (
                f"slides.html/.pdf skipped: the deck references local file(s) "
                f"outside figures/ that Marp's --allow-local-files would embed "
                f"into the rendered output: {preview}"
            )
            _log.warning(msg)
            marp_skip = (
                "unsafe_local_file_refs",
                msg,
                "Marp runs with --allow-local-files so it can load the quest's "
                "figures/*.png. To avoid exposing arbitrary local files "
                "(including .env secrets) in the rendered deck, FI only permits "
                "image paths under figures/, http(s):// URLs, and data: URIs. "
                "Edit slides.md so every image uses one of those forms, then "
                "re-render with `marp slides.md --allow-local-files "
                "-o slides.pdf`.",
            )
        else:
            # Apply the custom FI theme when its CSS is present; fall back to
            # the deck's built-in theme otherwise.
            theme_args = (
                ["--theme", str(THEME_PATH)] if THEME_PATH.is_file() else []
            )
            for ext in ("html", "pdf"):
                out_path = out_dir / f"slides.{ext}"
                ok, fail_reason = await _run_cli(
                    # --allow-local-files: without it Marp silently refuses to
                    # load the quest's figures/*.png (its default file-access
                    # block), leaving every figure slide blank. The inputs are
                    # our own generated figures, so it's safe to allow.
                    [marp_exe, str(slides_md), "--allow-local-files",
                     "--config-file", str(MARP_SETTINGS_PATH), *theme_args, "-o", str(out_path)],
                    cwd=out_dir, label=f"marp {ext}",
                )
                if ok:
                    result[f"slides_{ext}"] = out_path
                elif marp_skip is None and fail_reason is not None:
                    # Record only the FIRST failure — subsequent marp
                    # invocations almost always fail the same way (same
                    # CLI, same environment) and a single diagnostic
                    # covers both render targets cleanly.
                    marp_skip = fail_reason

        if marp_skip is not None:
            code, summary, how_to_fix = marp_skip
            # ``slides.md`` typically succeeds even when marp fails
            # (it's authored by an LLM, not the marp CLI), so the
            # H1 here is scoped to the actual failure surface
            # (html / pdf) rather than the umbrella "slides" kind —
            # the user opening their quest dir already sees
            # ``slides.md`` and shouldn't be told slides is missing.
            diag_path.write_text(
                render_skip_md(
                    requested_kind="slides",
                    display_name="slides.html / slides.pdf",
                    reason_code=code,
                    summary=summary,
                    how_to_fix=how_to_fix,
                ),
                encoding="utf-8",
            )
            result["slides_skipped"] = diag_path
        elif diag_path.is_file():
            # Success on every marp render — clean up any stale
            # diagnostic from a prior failed run. Mirrors the poster
            # generator pattern: a successful run must not leave a
            # ``*_skipped.md`` file on disk next to the artifact.
            try:
                diag_path.unlink()
            except OSError:
                pass

        # Pandoc branch: real PowerPoint (.pptx). Same .CMD-on-Windows
        # caveat — resolve via shutil.which. Note: pandoc-pptx failures
        # do NOT trigger ``slides_skipped.md`` — that diagnostic is
        # marp-specific (covers slides.html + slides.pdf which share
        # an engine). A pandoc-pptx skip is logged but doesn't fan out
        # to a third diagnostic; the user still gets ``slides.md`` to
        # open in any tool they like.
        # Rendered in-process with python-pptx, applying the same fi.css
        # design language as the HTML/PDF deck. This replaced a
        # `pandoc slides.md -o slides.pptx` shell-out for two reasons:
        # pandoc's built-in pptx template is unthemed (plain white Calibri),
        # so the one artifact a colleague is most likely to open looked
        # nothing like its siblings; and it needed pandoc on PATH, which is
        # exactly what a locked-down host lacks. python-pptx ships with FI,
        # so slides.pptx now always renders -- and stays editable.
        pptx_path = out_dir / "slides.pptx"
        if render_marp_to_pptx(
            slides_md, pptx_path, figures_dir=out_dir / "figures",
        ):
            result["slides_pptx"] = pptx_path

        return result

    async def _redo_flagged(
        self, art: QuestArtifacts, out_dir: Path, feedback, *, supervisor: ProxySupervisor | None,
    ) -> Path:
        """Write again only the slides the check flagged (its findings name pages; a page is a slide). The model sees the
        deck as it is and answers with one replacement per flagged slide; FI puts each back at its place, so every other
        slide is the same bytes. An answer that does not hold exactly one slide per flagged one changes nothing."""
        slides_md = out_dir / "slides.md"
        content = slides_md.read_text(encoding="utf-8")
        head, segments, breaks = split_deck(content)
        pages = sorted({
            f["page"] for f in feedback.findings
            if isinstance(f.get("page"), int) and 1 <= f["page"] <= len(segments)
        })
        if not pages:
            _log.info("slides: the check named no slide of the deck; nothing is redone")
            return slides_md
        deck = "\n\n".join(f"## Slide {i}\n\n{seg.strip()}" for i, seg in enumerate(segments, 1))
        figures = []
        if art.figures_dir and art.figures_dir.is_dir():
            figures = sorted(p.name for p in art.figures_dir.iterdir() if p.is_file())
        numbers = ", ".join(str(p) for p in pages)
        redo_paper = _paper_facts.without_marks(art.paper_md.read_text(encoding="utf-8")) if art.paper_md else ""
        figures, paper_numbers = paper_figure_set(redo_paper, figures, art.raw_state, art.quest_root)
        ctx = paper_and_claims(redo_paper, art.quest_root, art.paper_md)
        prompt = string.Template(REDO_PROMPT_PATH.read_text(encoding="utf-8")).safe_substitute(
            slide_numbers=numbers, count=str(len(pages)), deck=deck,
            figure_list=_figure_list(figures, paper_numbers, redo_paper),
            feedback=str(feedback).strip(), claims_rule=ctx.claims_rule, claims=ctx.claims,
            question=asked(art.raw_state),
        )
        text = await self._ask(art, prompt, supervisor=supervisor)
        reply = _math_as_dollars(_figures_as_own_paragraphs(_fences_as_slide_breaks(_reply_deck(text))))
        reply = _stars_as_meant(self._take_out_unchecked(reply, art, paper_numbers, redo_paper))
        pieces = [p for p in _split_slides(reply)[0] if p.strip()]
        if len(pieces) != len(pages):
            _log.warning("slides: asked for %d replacement slide(s) and got %d; the deck is unchanged",
                         len(pages), len(pieces))
            return slides_md
        for page, piece in zip(pages, pieces):
            segments[page - 1] = _same_margins(segments[page - 1], piece)
        slides_md.write_text(join_deck(head, segments, breaks), encoding="utf-8")
        _log.info("slides.md: slide(s) %s written again, the other %d kept", numbers, len(segments) - len(pages))
        return slides_md

    def _take_out_unchecked(self, text: str, art: QuestArtifacts, paper_numbers: dict[str, int], paper_md: str) -> str:
        """``text`` (titles, bullets and prose) without the sentences about a figure FI does not stand behind (the paper's
        own rule), and the figures of the paper's list under the paper's captions; each removal goes to the quest's
        run.log, not onto a slide."""
        try:
            raw_paper = art.paper_md.read_text(encoding="utf-8") if art.paper_md else ""
        except OSError:
            raw_paper = ""
        # A caption line under a figure of the paper's list is replaced by the paper's caption, which is FI's: it is put in first
        # and held out of the rule. Any other line naming a figure, a caption line with no paper caption to put in included,
        # is the model's and is read like any other text.
        held: dict[str, str] = {}
        text = _with_paper_captions(text, paper_numbers, paper_md, held)
        out, taken = take_out_unchecked(text, art.raw_state, art.quest_root, raw_paper)
        log_taken(taken, art.quest_root, "slides", _log)
        for token, line in held.items():
            out = out.replace(token, line)
        return out

    async def _ask(self, art: QuestArtifacts, prompt: str, *, supervisor: ProxySupervisor | None) -> str:
        own_supervisor = supervisor is None
        sup = supervisor or ProxySupervisor()
        endpoint = await resolve_endpoint_async(self.config.provider, sup)
        client = LLMClient(endpoint, run_log=quest_run_log(art.quest_root))
        try:
            text = await client.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.2,
                model=model_for_node(self.config.provider.node_models, "slides"),
                node="slides",
            )
            append_cost_row(art.quest_root / ".fi", node="slides", model=client.last_model, usage=client.last_usage,
                            client=client, messages=[{"role": "user", "content": prompt}], response=text)
        finally:
            await client.aclose()
            if self.config.provider.name in PROXY_PROVIDERS:
                await sup.release(self.config.provider.name)
            if own_supervisor:
                await sup.shutdown()
        return text

    async def _author_marp(
        self,
        art: QuestArtifacts,
        out_dir: Path,
        *,
        supervisor: ProxySupervisor | None,
        feedback: str = "",
    ) -> Path:
        paper_md = art.paper_md.read_text(encoding="utf-8") if art.paper_md else ""
        paper_md = _paper_facts.without_marks(paper_md)  # FI's values stay, its markers go
        figures = []
        if art.figures_dir and art.figures_dir.is_dir():
            figures = sorted(p.name for p in art.figures_dir.iterdir() if p.is_file())
        figures, paper_numbers = paper_figure_set(paper_md, figures, art.raw_state, art.quest_root)
        ctx = paper_and_claims(paper_md, art.quest_root, art.paper_md)
        prompt = string.Template(PROMPT_PATH.read_text(encoding="utf-8")).substitute(
            paper_md=ctx.paper,
            claims_rule=ctx.claims_rule,
            question=asked(art.raw_state),
            claims=ctx.claims,
            figure_list=_figure_list(figures, paper_numbers, paper_md),
        )
        note_prompt_fit(prompt, "slides", art.quest_root, ctx)
        if feedback:
            prompt = prompt.rstrip() + "\n\n" + feedback.strip() + "\n"
        own_supervisor = supervisor is None
        sup = supervisor or ProxySupervisor()
        endpoint = await resolve_endpoint_async(self.config.provider, sup)
        client = LLMClient(endpoint, run_log=quest_run_log(art.quest_root))
        try:
            text = await client.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.2,
                model=model_for_node(self.config.provider.node_models, "slides"),
                node="slides",
            )
            append_cost_row(art.quest_root / ".fi", node="slides", model=client.last_model, usage=client.last_usage,
                            client=client, messages=[{"role": "user", "content": prompt}], response=text)
        finally:
            await client.aclose()
            if self.config.provider.name in PROXY_PROVIDERS:
                await sup.release(self.config.provider.name)
            if own_supervisor:
                await sup.shutdown()

        # Math last among the repairs that look at fences: a deck a model separated
        # with bare ``` lines is only unfenced once _fences_as_slide_breaks has run.
        content = _math_as_dollars(
            _figures_as_own_paragraphs(_fences_as_slide_breaks(_reply_deck(text))))
        content = self._take_out_unchecked(content, art, paper_numbers, paper_md)
        # Append one References slide built from the quest's actual papers,
        # guaranteed rather than left to the LLM: the deck author only saw the
        # first 8000 chars of paper.md and would usually miss the References
        # section at the end. It lists the sources the paper cites most and
        # points to the paper for the rest; the web pages stay in the paper's
        # Further reading. Skip if the LLM already produced one.
        literature = art.raw_state.get("literature") or []
        ref_slide = render_references_marp_slide(
            cited_references(literature, paper_md, audience=self.config.output.audience),
            paper_md=paper_md)
        if ref_slide and "## References" not in content:
            content = content.rstrip() + "\n\n" + ref_slide + "\n"
        content = _stars_as_meant(content)
        content = _with_author_line(content, self.config.output)

        slides_md = out_dir / "slides.md"
        slides_md.write_text(content, encoding="utf-8")
        _log.info("slides.md written (%d bytes)", slides_md.stat().st_size)
        return slides_md


def _with_author_line(content: str, output) -> str:
    """Add the configured author line to the title slide, as a paragraph
    under its headings. The deck is unchanged when no author field is set."""
    parts = (output.author, output.affiliation, output.contact_email, output.url)
    line = " · ".join(" ".join(str(p).split()) for p in parts if str(p or "").strip())
    return _under_title(content, line, by_heading=False) if line else content


def _under_title(content: str, line: str, *, by_heading: bool = True) -> str:
    """``content`` with ``line`` as a paragraph at the end of the title slide: the first slide that holds a ``# `` heading.
    A deck with no such slide takes the first slide that holds any text (and says so in the log), so a cover or agenda
    slide before the title is never taken for it. ``by_heading=False``: always the first slide that holds text (the author
    line's selector)."""
    match = _FRONT_MATTER_RE.match(content)
    head = content[: match.end()] if match else ""
    body = content[len(head):]
    spans: list[tuple[int, int]] = []
    start = 0
    for brk in _SLIDE_BREAK_RE.finditer(body):
        spans.append((start, brk.start()))
        start = brk.end()
    spans.append((start, len(body)))
    texts = [(a, z) for a, z in spans if body[a:z].strip()]
    titled = [(a, z) for a, z in texts if _TITLE_HEADING_RE.search(body[a:z])] if by_heading else []
    if by_heading and not titled and texts:
        _log.info("slides: no slide holds a '# ' title heading; the line goes on the first slide that holds text")
    at = (titled or texts or [(0, len(body))])[0][1]
    if at >= len(body):
        return head + body.rstrip() + "\n\n" + line + "\n"
    return head + body[:at].rstrip() + "\n\n" + line + "\n\n" + body[at:]


_TITLE_HEADING_RE = re.compile(r"^# \S", re.MULTILINE)
_NOTE_BEGIN, _NOTE_END = "<!-- fi:marks-note -->", "<!-- /fi:marks-note -->"
_NOTE_BLOCK_RE = re.compile(r"\n*" + re.escape(_NOTE_BEGIN) + r".*?" + re.escape(_NOTE_END) + r"(\n*)", re.DOTALL)


def _without_marks_note(text: str) -> str:
    """``text`` without FI's note block (every copy), the lines around it closed up as they were before it was placed."""
    return _NOTE_BLOCK_RE.sub(lambda m: "\n\n" if len(m.group(1)) >= 2 else ("\n" if m.group(1) else ""), text)


def _take_out_marks_note(slides_md: Path) -> None:
    """Take out of the deck on disk the note an older FI put on the title slide (that the paper carries a mark): FI
    places none now. A deck that holds no note is not touched."""
    try:
        text = slides_md.read_text(encoding="utf-8")
        bare = _without_marks_note(text)
        if bare != text:
            slides_md.write_text(bare, encoding="utf-8")
    except OSError as e:
        _log.warning("slides: the old note on unconfirmed results could not be taken off the title slide (%s)", e)


# Markdown / Marp image reference: ``![alt](path ...)`` — captures the
# path token up to the first whitespace or closing paren (so Marp size
# hints like ``![bg fit](figures/x.png)`` and titles are excluded).
_IMG_REF_RE = re.compile(r"!\[[^\]]*\]\(\s*([^)\s]+)")


def _disallowed_local_image_refs(slides_md: Path) -> list[str]:
    """Return the image paths in ``slides_md`` that are NOT safe to expose
    to Marp's ``--allow-local-files``. That flag makes Marp read any local
    file the (LLM-authored) deck references — e.g. ``![](../../.env)`` —
    so we permit only our own ``figures/`` outputs, ``http(s)://`` URLs,
    and ``data:`` URIs. Absolute paths, parent-directory traversal, and
    any other local path are flagged so the caller refuses to run Marp."""
    try:
        text = slides_md.read_text(encoding="utf-8")
    except OSError:
        return []
    bad: list[str] = []
    for raw in _IMG_REF_RE.findall(text):
        p = raw.strip().strip("\"'")
        if p.lower().startswith(("http://", "https://", "data:")):
            continue
        # Local path: only figures/<name> with no parent-dir escape is OK.
        norm = p.replace("\\", "/").lstrip("./")
        segs = norm.split("/")
        if norm.startswith("figures/") and ".." not in segs:
            continue
        bad.append(p)
    return bad


_MARP_INSTALL_RECIPE = (
    "Install the Marp CLI. No-admin, no-Node option: "
    "`python launch.py --install-marp` drops the standalone binary "
    "(Node bundled, MIT licensed) into `tools/`, where FI finds it "
    "automatically; airgapped hosts can use `--install-marp-from "
    "<archive>`. Otherwise: `npm install -g @marp-team/marp-cli` "
    "(requires Node.js >=14). "
    "On a first run Marp downloads a Chromium build (~150 MB) for its "
    "PDF renderer; the download happens inside `marp` itself, so kick "
    "it off once manually (`marp --version` is enough) before re-running "
    "the quest. The slides.md source is still on disk next to this "
    "file — once marp is installed you can render it manually with "
    "`marp slides.md -o slides.pdf`."
)


_CHROMIUM_HOW_TO_FIX = (
    "Marp's PDF renderer depends on a bundled Chromium build that "
    "either failed to download or can't be launched. Run `marp "
    "--version` once from a terminal to trigger the puppeteer download "
    "(~150 MB) on a network that allows GitHub release downloads. "
    "Behind a corporate proxy you may need to set "
    "`PUPPETEER_EXECUTABLE_PATH` to point at a system Chrome/Chromium "
    "install; see https://pptr.dev/api/puppeteer.configuration. Re-run "
    "the quest after the download completes; `slides.md` is still on "
    "disk and can be rendered manually."
)


def _classify_marp_failure(
    *,
    label: str,
    code: int | None,
    stderr_tail: str,
    timed_out: bool,
) -> tuple[str, str, str]:
    """Map a failed marp invocation to a ``(reason_code, summary,
    how_to_fix)`` triple suitable for :func:`render_skip_md`.

    Inspecting stderr lets us tell apart "chromium missing" (a known
    first-run failure on locked-down hosts) from a generic non-zero
    exit. The chromium probe is a substring scan against
    :data:`_CHROMIUM_SIGNATURES`; case-insensitive because marp
    versions disagree on capitalization in their error messages.
    """
    if timed_out:
        return (
            "marp_timeout",
            f"{label} exceeded its 120 s timeout; slides render skipped.",
            (
                "The marp invocation took longer than the 120 s "
                "budget. The first-ever marp run downloads Chromium "
                "(~150 MB); retry after the cache is populated. If it "
                "still times out, raise the `timeout_s` in "
                "`generation/slides.py:_run_cli`."
            ),
        )
    stderr_lower = stderr_tail.lower()
    if any(sig in stderr_lower for sig in _CHROMIUM_SIGNATURES):
        return (
            "chromium_missing",
            (
                f"{label} failed because marp could not locate its "
                f"Chromium dependency. stderr tail:\n\n```\n"
                f"{stderr_tail.strip()}\n```"
            ),
            _CHROMIUM_HOW_TO_FIX,
        )
    rc_repr = "killed" if code is None else str(code)
    return (
        f"marp_rc_{rc_repr}",
        (
            f"{label} exited with rc={rc_repr}; slides render skipped. "
            f"stderr tail:\n\n```\n{stderr_tail.strip()}\n```"
        ),
        (
            "Marp reported a render error. Most common cause: a "
            "malformed Marp directive in `slides.md` (theme name "
            "typo, unbalanced frontmatter). Open `slides.md` and try "
            "rendering manually with `marp slides.md -o slides.pdf` "
            "to see the full error context."
        ),
    )


async def _run_cli(
    argv: list[str], *, cwd: Path, label: str, timeout_s: float = 120.0,
) -> tuple[bool, tuple[str, str, str] | None]:
    """Run a render CLI and log+swallow any failure.

    Returns ``(ok, fail_reason)``:
      * ``ok`` is True iff the process exited 0.
      * ``fail_reason`` is the ``(code, summary, how_to_fix)`` triple
        the caller can plug into :func:`render_skip_md`, or ``None``
        for non-marp invocations (the caller decides whether to write
        a diagnostic; pandoc-pptx for example doesn't).

    The slide generator wants all three target formats to be
    independent — a failing `marp pdf` should not stop `pandoc pptx`
    from running, and a spawn-time exception (the path became invalid
    between `shutil.which` and `create_subprocess_exec`, permission
    denied, exec-format error, etc.) must NOT abort the whole
    generator either."""
    is_marp = label.startswith("marp ")
    try:
        # The whole tree (core/proc_tree.py): Marp starts a headless browser, and on a timeout or a cancelled quest
        # that browser must stop too, not keep running with the output pipes open.
        tree = await AsyncProcessTree.start(
            *argv,
            cwd=str(cwd),
            # Marp reads stdin until it closes, even when given a file. A
            # quest whose stdin is an open pipe (a background shell; the web
            # launcher passes on the server's stdin) left Marp waiting until
            # the 120 s timeout.
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except (FileNotFoundError, PermissionError, OSError) as e:
        _log.warning("%s spawn failed: %r; skipped", label, e)
        if is_marp:
            return False, (
                "marp_spawn_failed",
                (
                    f"{label} could not be spawned: {e!r}. shutil.which "
                    "resolved marp but the OS refused the exec — likely "
                    "a stale PATH entry or a `.cmd` shim that vanished."
                ),
                _MARP_INSTALL_RECIPE,
            )
        return False, None
    proc = tree.proc
    aborted = False
    try:
        _stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_s,
        )
    except asyncio.TimeoutError:
        _log.warning("%s timeout (%.0fs); skipped", label, timeout_s)
        await tree.aclose(aborted=True)  # the whole tree, also a helper left holding the output pipe
        if is_marp:
            return False, _classify_marp_failure(
                label=label, code=None, stderr_tail="", timed_out=True,
            )
        return False, None
    except asyncio.CancelledError:
        aborted = True  # the program may have exited while what it started still holds the output pipe
        raise
    finally:
        await tree.aclose(aborted=aborted)
    if proc.returncode != 0:
        stderr_tail = stderr.decode("utf-8", errors="replace")[-400:]
        _log.warning(
            "%s rc=%d stderr=%s",
            label, proc.returncode, stderr_tail,
        )
        if is_marp:
            return False, _classify_marp_failure(
                label=label,
                code=proc.returncode,
                stderr_tail=stderr_tail,
                timed_out=False,
            )
        return False, None
    return True, None


def _reply_deck(text: str) -> str:
    """The deck in the model's reply: without an outer code fence and without end tags that close nothing, inside the
    fence or after it."""
    return without_unopened_end_tags(_strip_outer_fence(without_unopened_end_tags(text)))


def _strip_outer_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```") and s.endswith("```"):
        # remove first fence line and trailing fence
        first_nl = s.find("\n")
        if first_nl > 0:
            s = s[first_nl + 1 : -3].rstrip()
    return s


_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\n.*?\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_SLIDE_BREAK_RE = re.compile(r"^---[ \t]*$", re.MULTILINE)


def split_deck(content: str) -> tuple[str, list[str], list[str]]:
    """A deck as ``(front matter, one text per slide, the break lines between them)``; :func:`join_deck` gives
    ``content`` back exactly. The Nth slide is the Nth page of the rendered deck."""
    match = _FRONT_MATTER_RE.match(content)
    head = content[: match.end()] if match else ""
    segments, breaks = _split_slides(content[len(head):])
    return head, segments, breaks


_CODE_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)")


def _scan_lines(body: str):
    """``(offset, line, in_code)`` for each line of ``body``; ``in_code`` is True for a fence's opening line, its content
    and its closing line. CommonMark: a fence closes only on a line of the same character, at least as long, and nothing
    but spaces or tabs after it; one never closed runs to the end. The one rule for every reader of the deck."""
    fence = ""
    offset = 0
    for line in body.splitlines(keepends=True):
        opened = _CODE_FENCE_RE.match(line.rstrip("\r\n"))
        in_code = bool(fence)
        if fence:
            if opened and opened.group(1)[0] == fence[0] and len(opened.group(1)) >= len(fence) \
                    and not opened.group(2).strip(" \t"):
                fence = ""
        elif opened:
            fence = opened.group(1)
            in_code = True
        yield offset, line, in_code
        offset += len(line)


def _split_slides(body: str) -> tuple[list[str], list[str]]:
    """``body`` cut at its slide breaks. A ``---`` line inside a fenced code block is code, not a break."""
    segments: list[str] = []
    breaks: list[str] = []
    start = 0
    for offset, line, in_code in _scan_lines(body):
        text = line.rstrip("\r\n")
        if not in_code and _SLIDE_BREAK_RE.fullmatch(text):
            segments.append(body[start:offset])
            breaks.append(text)
            start = offset + len(text)
    segments.append(body[start:])
    return segments, breaks


def join_deck(head: str, segments: list[str], breaks: list[str]) -> str:
    out = [head]
    for i, seg in enumerate(segments):
        out.append(seg)
        if i < len(breaks):
            out.append(breaks[i])
    return "".join(out)


def _same_margins(old: str, new: str) -> str:
    """``new`` with the blank lines around ``old``, so the break lines stay where they were."""
    lead = old[: len(old) - len(old.lstrip())]
    trail = old[len(old.rstrip()):]
    return lead + new.strip() + trail


def restore_slides(slides_md: Path, saved_md: Path, pages: list[int]) -> None:
    """Put slides ``pages`` (1-based) of ``saved_md`` back into ``slides_md``; every other slide is left alone. Does
    nothing when the two decks do not have the same number of slides."""
    head, segments, breaks = split_deck(slides_md.read_text(encoding="utf-8"))
    _, old_segments, _ = split_deck(saved_md.read_text(encoding="utf-8"))
    if len(old_segments) != len(segments):
        return
    for page in pages:
        if 1 <= page <= len(segments):
            segments[page - 1] = old_segments[page - 1]
    slides_md.write_text(join_deck(head, segments, breaks), encoding="utf-8")
_BARE_FENCE_LINE_RE = re.compile(r"^```[ \t]*$", re.MULTILINE)


_FIGURE_LINE_RE = re.compile(r"^\s*!\[(?P<alt>[^\]]*)\]\([^)]*\)\s*$")

# Math the way a deck's renderers read it: ``$x$`` and ``$$x$$``. Models also write
# ``\(x\)`` and ``\[x\]``. Marp reads ``\(`` as an escaped parenthesis and prints
# "((T_0=1.5))" with the underscore raw, and the pptx builder shows the LaTeX source
# as text. The paper already reads both spellings (``generation/_pandoc.py``).
_PAREN_MATH_RE = re.compile(r"(?<!\\)\\\((.+?)(?<!\\)\\\)")
_BRACKET_MATH_RE = re.compile(r"(?<!\\)\\\[(.+?)(?<!\\)\\\]", re.DOTALL)
_CODE_SPAN_SPLIT_RE = re.compile(r"(`[^`\n]*`)")


def _math_as_dollars(content: str) -> str:
    """Write ``\\(x\\)`` as ``$x$`` and ``\\[x\\]`` as ``$$x$$``, so every renderer of
    the deck reads the same math.

    The text inside is stripped, because a ``$`` renderer will not open math on a
    space. Fenced code blocks and inline code spans are left as written, an escaped
    backslash before the parenthesis (``\\\\(``) is not a delimiter, and a deck that
    already uses ``$`` comes back unchanged."""

    def convert(text: str) -> str:
        text = _BRACKET_MATH_RE.sub(lambda m: "$$" + m.group(1).strip() + "$$", text)
        return _PAREN_MATH_RE.sub(lambda m: "$" + m.group(1).strip() + "$", text)

    return _outside_fences(content, lambda part: "".join(
        piece if position % 2 else convert(piece)
        for position, piece in enumerate(_CODE_SPAN_SPLIT_RE.split(part))
    ))


def _outside_fences(content: str, convert) -> str:
    """``content`` with ``convert`` applied to each stretch of it that is not in a fenced code block."""
    parts: list[tuple[bool, str]] = []          # (is fenced code, text), in order
    for _offset, line, in_code in _scan_lines(content):
        if parts and parts[-1][0] == in_code:
            parts[-1] = (in_code, parts[-1][1] + line)
        else:
            parts.append((in_code, line))
    return "".join(part if in_code else convert(part) for in_code, part in parts)


# What holds a star that is no mark: an escaped character, code, math, a comment or a tag, a link's or a picture's
# address. Then the marks themselves: a run of stars.
_STAR_SCAN_RE = re.compile(
    r"(?P<tick>`+)(?!`).*?(?<!`)(?P=tick)(?!`)|" + MATH_SPAN_RE.pattern
    + r"|\\[^\w\s]|<!--.*?-->|</?[A-Za-z][^<>\n]*>|(?<=\])\([^()\n]*\)|https?://[^\s*]+|(?P<stars>\*+)", re.DOTALL)
_BLOCK_START_RE = re.compile(r"[ \t]*(?:[-*+][ \t]|\d+[.)][ \t]|#{1,6}[ \t]|>|\|)")


def _stars_as_meant(content: str) -> str:
    """``content`` with every star that marks no emphasis written ``\\*``, so that every renderer prints it as a star.

    Markdown pairs a star with any star before it: in ``**a final size of z*.**`` the star of ``z*`` ended the bold, and
    in ``k*q and m*q`` the two stars went missing and the text between them turned italic. A star is a mark here only
    when it has a partner of the same strength in its paragraph, list item or table cell, and a single one opens nothing
    straight after a letter, a digit or a closing bracket."""

    def convert(part: str) -> str:
        blocks: list[str] = []
        alone = True  # the next line starts a block of its own
        for line in part.splitlines(keepends=True):
            if alone or not line.strip() or _BLOCK_START_RE.match(line):
                blocks.append(line)
            else:
                blocks[-1] += line
            alone = not line.strip() or line.lstrip().startswith("#")
        return "".join(
            "".join(_stars_in_block(cell) for cell in re.split(r"((?<!\\)\|)", block))
            if block.lstrip().startswith("|") else _stars_in_block(block)
            for block in blocks
        )

    return _outside_fences(content, convert)


def _stars_in_block(text: str) -> str:
    """One block of inline text with the star runs that find no partner escaped (:func:`_stars_as_meant`)."""
    if "*" not in text:
        return text
    runs = [m.span() for m in _STAR_SCAN_RE.finditer(text) if m.group("stars")]
    left_over = [end - start for start, end in runs]  # how many stars of each run have no partner yet
    openers: list[int] = []
    for i, (start, end) in enumerate(runs):
        before, after = text[start - 1: start] or " ", text[end: end + 1] or " "
        word_before, word_after = before.isalnum(), after.isalnum()
        # CommonMark's two conditions for a run that may open and one that may close.
        opens = not after.isspace() and (word_after or not word_before)
        closes = not before.isspace() and (word_before or not word_after)
        if not opens and not closes:
            left_over[i] = 0  # a list marker, a rule, a star between spaces: read as it stands
            continue
        if left_over[i] == 1 and (before in ")]}$`" or (word_before and ord(before) < 0x2E80)):
            opens = False
        while closes and left_over[i]:
            same = [k for k, o in enumerate(openers) if left_over[o] == left_over[i]]
            # A run of three or more is a bold and an italic mark in one; a run of two is never cut into two italics.
            longer = [k for k, o in enumerate(openers) if left_over[o] >= 3] if left_over[i] < 3 else []
            within = [len(openers) - 1] if openers and left_over[i] >= 3 else []
            found = same or longer or within
            if not found:
                break
            del openers[found[-1] + 1:]
            taken = min(left_over[i], left_over[openers[-1]])
            left_over[i] -= taken
            left_over[openers[-1]] -= taken
            if not left_over[openers[-1]]:
                openers.pop()
        if opens and left_over[i]:
            openers.append(i)
    out, at = [], 0
    for (start, end), left in zip(runs, left_over):
        out += [text[at:start], "\\*" * (end - start) if left == end - start else text[start:end]]
        at = end
    return "".join(out) + text[at:]


def _figures_as_own_paragraphs(content: str) -> str:
    """Put a blank line around each figure line that has text directly above
    or below it.

    Text on the next line joins the figure's paragraph, and the theme can fit
    a figure into the room left on its slide only when the figure is a
    paragraph of its own. gemma4 wrote its "**Figure 2:** ..." caption on the
    line under the image, and the caption ended up below the slide's bottom
    edge. Background figures (``![bg ...]``) are not in the text flow and are
    left alone, as is anything inside a code fence."""
    lines = content.split("\n")
    out: list[str] = []
    in_code = False
    for index, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _FIGURE_LINE_RE.match(line)
        if match is None or "bg" in match.group("alt").split():
            out.append(line)
            continue
        if out and out[-1].strip():
            out.append("")
        out.append(line)
        if index + 1 < len(lines) and lines[index + 1].strip():
            out.append("")
    return "\n".join(out)


def _fences_as_slide_breaks(content: str) -> str:
    """Treat bare ``` lines as slide breaks when the deck has no ``---`` break.

    A model copying the fenced examples in the prompt can separate its slides
    with ``` instead of ``---``. Marp then renders the deck as a few slides
    full of code blocks, and the pptx drops every fenced slide. A deck with at
    least one real ``---`` break is left alone, so its code blocks survive."""
    match = _FRONT_MATTER_RE.match(content)
    head = content[: match.end()] if match else ""
    body = content[len(head):]
    if _SLIDE_BREAK_RE.search(body) or not _BARE_FENCE_LINE_RE.search(body):
        return content
    slides = [s.strip() for s in _BARE_FENCE_LINE_RE.split(body)]
    return head + "\n" + "\n\n---\n\n".join(s for s in slides if s) + "\n"
