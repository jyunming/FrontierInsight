"""The text a free-text reply (the slides, the talk script) holds, without the end of the envelope it came in.

A model that was trained to write long text as the argument of a tool call sometimes closes that call after its answer
(``</parameter>``, ``</invoke>``), though FI offers it no tool and it opened none. The deck's last slide then printed the
two tags. What tells such a tag from the text's own markup is not its name but that it closes nothing: the reply never
opened it. A JSON reply (the poster) needs none of this: its parser ends at the object's last brace.
"""

from __future__ import annotations

import re

_END_TAG_RE = re.compile(r"</([A-Za-z_][\w:.-]*)\s*>\s*\Z")


def without_unopened_end_tags(text: str) -> str:
    """``text`` without the closing tags at its very end that close nothing it opened. Any other text comes back as it was."""
    while (m := _END_TAG_RE.search(text)) is not None:
        name = re.escape(m.group(1))
        opened = len(re.findall(rf"<{name}(?=[\s/>])", text))
        closed = len(re.findall(rf"</{name}\s*>", text))
        if closed <= opened:
            break
        text = text[: m.start()].rstrip()
    return text
