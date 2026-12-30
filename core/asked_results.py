"""The one table of the results the topic asks for, written by FI from its own records and placed in the paper's results.

When the topic compares the values of a setting, the table sets them side by side (:func:`comparison`).

Without it the results a topic asks for depend on where the writer happens to put them: a rewrite of the whole paper drops
what the earlier draft placed. FI therefore lists each quantity the topic asks for and FI holds a value for
(:func:`core.goal_coverage.asked_answers`) in a table: the plan's label of the quantity (:func:`_title`), its value as FI's key fills it
everywhere else in the paper (a ``{{v:...}}`` key, so the value checks see it and the goal check counts it as placed), and
the setting the value is at when the key names one. A quantity FI holds no value for is no row. The table is FI's block
``{{asked_results}}`` (core/paper_facts.py ``BLOCK_NAMES``): it is put in after every write round and replaced, never
repeated, and its text is plain: it carries no word about how FI got the values.

This module only builds the text and finds the place; the engine writes the file (``Engine._place_blocks``).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable

from generation import _tables as _pdf_tables

#: Where the engine keeps the table's text (the block's file, core/paper_facts.py ``_BLOCK_FILES``). ``{n}`` is its number.
FILE = Path(".fi") / "asked_results.md"
#: The tables that do not fit the body (:func:`split`), for the supplement (core/supplement.py ``MORE``).
MORE_FILE = Path(".fi") / "asked_results_more.md"
_MOVED = re.compile(r"(?m)^\*\*Table (S\d+)\.\*\* (.+)$")  # a caption of the supplement's tables
# where a caption stops saying what the table gives and starts on how to read it
_SHORT = re.compile(r"; the columns are |, as the study's own analysis|, at (?=[^,;]* = )|\. ")
_AT = re.compile(r", at ([^;]*? = .*?)\.(?=\s|$)")  # the settings a caption says its table is at
#: The tables of results the paper's own text shows, and the room all the tables FI prints in it have, those of the "Best
#: design found" section too (:func:`generation._tables.printed_lines`): about one page. A study made 17, half of its pages;
#: with only their number bounded, five long ones still took four and a half pages of 17. The tenth over a page is what the
#: estimate can be off by.
MAX_BODY = 2
ROOM = round(_pdf_tables.PAGE_LINES * 1.1)
#: The rank of a table for the body (:func:`split`). A result has 0 (what the topic asks for) to 3. The tables of the "Best
#: design found" section, which stand there and count no towards :data:`MAX_BODY`: the baseline against the best design, the best
#: value of each alternative, the limited and the named designs, the design variables. Last, what a check, a timing or a
#: diagnostic of the study gave; and one that never stands in the body.
BASELINE, ALTERNATIVES, DESIGN, VARIABLES, ASIDE, NEVER = -1, 4, 5, 6, 7, 9
IN_SUPPLEMENT = " (in the supplement)"
CAPTION = "**Table {n}.** The quantities the study set out to determine."
NUMBER = "{n}"
NEXT = "{n+1}"  # the number of a second table of the block
_NUMBERS = re.compile(r"\{n(?:\+(\d+))?\}")
#: The table of what the topic compares (:func:`comparison`): one row per value of the setting, one column per result.
COMPARED = "**Table {n}.** The results for each %s.%s"
RANGES = " A range is the smallest to the largest value over the other settings it was run at."
SOME = " With k of n settings, it has a value at k of the n."
MARGINS = " After \u00b1 is the half-width of the %s%% confidence interval."
MAX_LEVELS, MAX_COLUMNS = 12, 7  # a page's width and height
MAX_SETTINGS = 50_000  # a record of more (every value compared inside each run) takes minutes at every write round

_SNAKE = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+")
_CAPTION = re.compile(r"^[ \t]*(?:\*\*|\*|_)?Table[ \t]+(\d+)\b", re.M | re.I)
_BLOCK = re.compile(r"<!-- fi:fact-asked_results -->.*?<!-- /fi:fact-asked_results -->", re.S)
_SOME = re.compile(r"\(\d+ of \d+ settings\)")
_PLACEHOLDER = re.compile(r"\{\{\s*asked_results\s*\}\}")


def _plain(name: str) -> str:
    """A name as a person reads it: an identifier of the code (``rate_constant``) is words."""
    return name.replace("_", " ") if _SNAKE.fullmatch(name.strip()) else name


def _title(protocol: dict[str, Any] | None, metric: str) -> str:
    """What the table calls a result: the plan's label of it, else its own name in words. Never the words of the question it was
    listed under: the title says what the numbers are, and a question ("whether a new state appears") or a claim ("the worst
    case found") over them says they answer it."""
    from . import results_by_setting as _rbs

    return _rbs.plain_label(protocol, metric, _plain(metric))


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _with_interval(rec: Any, got: Any) -> Any:
    """The key that fills (``got``) as the same key with its interval when FI can fill that too (``mean_ci``, as the writer's
    list of keys offers it), else ``got`` itself: a value is shown with its uncertainty wherever FI holds one."""
    from . import paper_values as _values

    if got is None:
        return None
    head, at, tail = got.key.partition(" @ ")
    if not at or ":" in head or head in rec.answers:
        return got
    with_ci = _values.resolve(_values.placeholder(f"{head}:mean_ci{at}{tail}"), rec)
    return with_ci if with_ci.filled else got


def _figures(value: Any) -> set[str]:
    """The numbers of a filled key as the paper writes them: two that differ in rounding noise are one."""
    from . import paper_values as _values

    return {_values.sig(x, 4) for x in value.numbers}


def _at_level(rec: Any, metric: str, axis: str, level: Any) -> Any:
    """``metric`` at one value of the setting ``axis``: from its smallest to its largest value over the other settings when it
    changes with them (or when some of them gave no number, which the cell says), else its one value there with its margin when
    FI has one; ``None`` when no key fills, and when it was run at several other settings and their range cannot be given: a
    mean over them is no value of this setting."""
    from . import paper_values as _values

    where, _why = rec._at_where(metric, {axis: level})
    if where is None:
        return None
    here = [c["cell"] for c in rec.carrying(metric) if c["cell"].get(axis) == where.get(axis)]
    held = {a for cell in here for a in cell}
    each = {a: _values.Pick("each") if isinstance(p, _values.Pick) and a in held else p for a, p in where.items()}
    key = _values._line_key(metric, "mean", each, rec.aliases())
    spread = _values.resolve(f"{key[:-2]} | range:{_values.RANGE_BRIEF}}}}}", rec)
    if spread.filled and (len(_figures(spread)) > 1 or _SOME.search(spread.text)):
        return spread
    if not spread.filled and len({json.dumps(cell, default=str, sort_keys=True) for cell in here}) > 1:
        return None
    got = rec.asked_value(metric, {axis: level})
    if not got.filled:
        return spread if spread.filled else None
    head, at, tail = got.key.partition(" @ ")
    margin = _values.resolve(_values.placeholder(f"{head}:pm{at}{tail}"), rec) if at and ":" not in head else got
    return margin if margin.filled and "\u00b1" in margin.text else got  # an interval alone would read as a range over settings


def _differ(cells: list[Any]) -> bool:
    return len({frozenset(_figures(c)) or c.text for c in cells}) > 1


def comparison(rec: Any, asked: list[dict[str, Any]], protocol: dict[str, Any] | None,
               compared: list[str]) -> tuple[str, dict[str, set[Any]]]:
    """``(markdown, {metric: the values of the setting it has a cell at})``: the table that sets the values of the setting the
    topic compares (``compared``, the plan's settings in the topic's order; the first that gives a table) side by side. The
    columns are the quantities the topic asks for, then the plan's other results that differ between the values; never a
    diagnostic. ``("", {})`` when the topic compares no setting of the study, for a search for the best design (its table
    is core/best_design_report.py's), when nothing asked has a value at two of the values, and when every result is the
    same at all of them."""
    from . import contract as _contract
    from . import paper_facts as _facts
    from . import paper_values as _values

    plan = protocol if isinstance(protocol, dict) else {}
    if rec is None or not asked or not compared or plan.get("optimisation"):
        return "", {}
    if len(rec.cells) > MAX_SETTINGS:
        logging.getLogger(__name__).info("[write] %d settings are too many for a comparison table; the results are listed "
                                         "one by one", len(rec.cells))
        return "", {}
    wanted = list(dict.fromkeys(a["metric"] for a in asked))
    roles = _contract.raw_roles(plan)
    others = [str(m["id"]) for role in ("result", "physical_bound") for m in plan.get("metrics") or []
              if isinstance(m, dict) and m.get("id") and m.get("role") and roles.get(str(m["id"])) == role]
    for axis in dict.fromkeys(rec.real(a) for a in compared):
        levels = list(rec.axes().get(axis, []))
        if not 2 <= len(levels) <= MAX_LEVELS or not all(_values._addressable(v) for v in levels):
            continue  # a value no key can name would be missing from a table of "each"
        columns: list[tuple[str, list[Any]]] = []
        for metric in dict.fromkeys([*wanted, *others]):
            if len(columns) == MAX_COLUMNS:
                break
            if metric not in rec.metrics() or metric in rec.left_out:
                continue
            cells = [_at_level(rec, metric, axis, v) for v in levels]
            held = [c for c in cells if c is not None]
            if held and (metric in wanted or (len(held) > 1 and _differ(held))):
                columns.append((metric, cells))
        if not any(m in wanted and sum(c is not None for c in cells) > 1 for m, cells in columns) or not any(
                _differ([c for c in cells if c is not None]) for _m, cells in columns):
            continue
        filled = [c for _m, cells in columns for c in cells if c is not None]
        notes = (RANGES if any("| range" in c.key and len(_figures(c)) > 1 for c in filled) else "") + (
            SOME if any(_SOME.search(c.text) for c in filled) else "") + (
            MARGINS % _facts.interval_level_percent() if any("\u00b1" in c.text for c in filled) else "")
        setting = _plain(rec.label(axis))
        head = [setting[:1].upper() + setting[1:], *(_title(protocol, m) for m, _c in columns)]
        said = setting[:1].lower() + setting[1:] if re.match(r"[A-Z][a-z]", setting) else setting
        lines = [COMPARED % (_cell(said), notes), "", "| " + " | ".join(map(_cell, head)) + " |",
                 "|" + "|".join(["---", *["---:"] * len(columns)]) + "|"]
        for k, level in enumerate(levels):
            row = [cells[k] for _m, cells in columns]
            lines.append("| " + " | ".join([_cell(str(level)), *(_values.placeholder(c.key) if c else "–" for c in row)]) + " |")
        return "\n".join(lines), {m: {v for v, c in zip(levels, cells) if c is not None} | {("setting", axis)}
                                  for m, cells in columns}
    return "", {}


def table(rec: Any, asked: list[dict[str, Any]], protocol: dict[str, Any] | None,
          compared: list[str] | None = None) -> str:
    """The table's markdown (its caption numbered ``{n}``), ``""`` when FI holds a value for none of the quantities
    asked. One row per key, in the topic's order; the value cell is the key that fills, so the paper's value
    checks read it as they read any other number. A quantity asked at a setting (its ``at``) is that one key
    (:meth:`core.paper_values.Records.answer_keys`), and no row when it does not fill; one asked at no setting has the row
    of its value over all of them, or a row at each value of the one setting it changes along, and none when it changes
    along several; quantities given one key are one row. ``rec`` is :class:`core.paper_values.Records`. With ``compared`` (the settings the topic compares) the block begins with the table
    of :func:`comparison`, and a quantity that table gives has no row of its own."""
    from . import paper_values as _values

    if rec is None or not asked:
        return ""
    try:
        side_by_side, given = comparison(rec, asked, protocol, compared or [])
    except Exception as e:  # noqa: BLE001 -- the table of one row per quantity is still made
        logging.getLogger(__name__).warning("[write] the comparison table could not be made (%s: %s)", type(e).__name__, str(e)[:200])
        side_by_side, given = "", {}

    def shown(a: dict[str, Any]) -> bool:
        """Whether the comparison gives it: asked at one of the values compared and nothing else, or at no setting, unless
        it has a row at each value of another setting (it changes along that one alone)."""
        cells = given.get(a["metric"])
        if cells is not None and not a.get("at"):
            rows = rec.answer_keys(a["metric"])
            along = {rec.real(k) for k, p in _values.parse(_values.placeholder(rows[0].key)).where.items()
                     if p.kind == "value"} if len(rows) > 1 else set()
            return not along or any(("setting", x) in cells for x in along)
        at = {("setting", rec.real(str(k))): v for k, v in (a.get("at") or {}).items()}
        return cells is not None and (not at or (len(at) == 1 and next(iter(at)) in cells and any(
            _values._key_names(v, next(iter(at.values()))) for v in cells if not isinstance(v, tuple))))

    asked = [a for a in asked if not shown(a)]
    rows: list[tuple[str, str, str]] = []
    done: set[str] = set()
    varied = set(rec.varied())
    for a, one in [(a, one) for a in asked for one in rec.answer_keys(a["metric"], a.get("at"))]:
        if one.key in done:  # two asked quantities given one key are one row
            continue
        done.add(one.key)
        got = _with_interval(rec, one)
        try:
            where = _values.parse(_values.placeholder(got.key)).where.items()
        except Exception:  # noqa: BLE001 -- a key that cannot be read again names no setting
            where = []
        # the setting is named only along an axis the study varies and this quantity takes more than one value on
        axes = [(rec.real(k), p.value) for k, p in where if p.kind == "value" and rec.real(k) in varied
                and len(rec.values_of(a["metric"], rec.real(k))) > 1]
        label = _title(protocol, a["metric"])
        said = _values.design_label(rec, got.key)  # which design its rows ran at, from FI's record (``design_from``)
        label += f", {said}" if said else ""
        setting = ", ".join(f"{_plain(rec.label(axis))} = {value}" for axis, value in axes)
        rows.append((_cell(label), _values.placeholder(got.key), _cell(setting)))
    if not rows:
        return side_by_side
    with_setting = any(r[2] for r in rows)
    head = ["Quantity", "Value"] + (["At"] if with_setting else [])
    lines = [*([side_by_side, "", CAPTION.replace(NUMBER, NEXT)] if side_by_side else [CAPTION]), "", "| " + " | ".join(head) + " |", "|" + "|".join(["---", "---:"] + (["---"] if with_setting else [])) + "|"]
    for label, value, setting in rows:
        lines.append("| " + " | ".join([label, value] + ([setting] if with_setting else [])) + " |")
    return "\n".join(lines)


def numbered(block: str, markdown: str, at: int) -> str:
    """``block`` (this module's text) with the numbers of its tables, placed at offset ``at`` of ``markdown``."""
    n = number_at(markdown, at, 1 + max((int(m.group(1) or 0) for m in _NUMBERS.finditer(block)), default=0))
    return _NUMBERS.sub(lambda m: str(n + int(m.group(1) or 0)), block)


def joined(blocks: list[str]) -> str:
    """Several texts of this block, one after another, their tables numbered on (``{n}``, ``{n+1}``, ...)."""
    out, first = [], 0
    for block in (b for b in blocks if b):
        steps = [int(m.group(1) or 0) for m in _NUMBERS.finditer(block)]
        out.append(_NUMBERS.sub(lambda m, k=first: "{n%s}" % (f"+{k + int(m.group(1) or 0)}" if k + int(m.group(1) or 0) else ""), block))
        first += max(steps, default=-1) + 1
    return "\n\n".join(out)


def title_of(table: str) -> str:
    """The first line of a table's text without its number: what one table is known by."""
    parts = table.split("**", 2)
    return (parts[2] if len(parts) == 3 else table).strip().split("\n", 1)[0].strip()


def marked(table: str, moved: set[str]) -> str:
    """A table as the writer is shown it: without its number, its title marked when it is one of ``moved``."""
    title, _nl, rest = table.split("**", 2)[2].strip().partition("\n")
    return f"{title}{IN_SUPPLEMENT if title.strip() in moved else ''}{_nl}{rest}"


def split(tables: list[tuple[int, str]], chosen: list[str],
          filled: Callable[[str], str] = str) -> tuple[list[str], list[str]]:
    """``(the tables the paper's body shows, those for the supplement)``, each in the order given. ``tables``: each with its
    rank (:data:`BASELINE` and on); ``chosen``: the titles (:func:`title_of`) the tables stage named for the body, the most
    important first; without a usable choice the lowest ranks come first. ``filled`` gives a table as it is printed, its value
    keys filled: that is what is measured.

    One order and one room (:data:`ROOM`) for all of them. The baseline against the best design and the first table of results
    stay, whatever they take together. Then, each only while the total fits: the main table of the plan or the study's files when
    that first one lists what the topic asks for, the best value of each alternative, a second table of results, the rest of the design's section, and a check, timing or diagnostic that was named. One longer than the room by
    itself is never in the body, and the next in the order takes its place."""
    tables = [(rank, t) for rank, t in tables if t]
    in_section = [rank == BASELINE or ALTERNATIVES <= rank < ASIDE for rank, _t in tables]  # it has no caption there
    lines = [_pdf_tables.printed_lines(t.partition("\n")[2] if own else filled(t)) for own, (_r, t) in zip(in_section, tables)]
    fit = sorted((i for i, (rank, _t) in enumerate(tables) if rank != NEVER and lines[i] <= ROOM), key=lambda i: tables[i][0])
    named = [i for title in chosen for i in fit if title_of(tables[i][1]) == title]

    def of(first: int, last: int) -> list[int]:
        return [i for i in fit if first <= tables[i][0] <= last]

    results, aside = of(0, 3), [i for i in named if tables[i][0] == ASIDE]
    if all(rank >= ASIDE for rank, _t in tables):  # a study with no table of results shows what it has
        results, aside = of(ASIDE, ASIDE), []
    picked = [i for i in named if i in results]
    if picked and len(results) > MAX_BODY:  # one nobody named stands only in a study of a few, or when none that was named fits
        results = [i for i in results if i in picked or tables[i][0] == 0]
    results = list(dict.fromkeys([*(i for i in results if tables[i][0] == 0), *picked, *results]))
    needed = [*of(BASELINE, BASELINE), *results[:1]]
    main = next((n for n, i in enumerate(results, 1) if tables[i][0]), 1)
    keep: list[int] = []
    for i in dict.fromkeys([*needed, *results[:main], *of(ALTERNATIVES, ALTERNATIVES), *results[main:], *of(DESIGN, VARIABLES), *aside]):
        full = not in_section[i] and sum(not in_section[k] for k in keep) == MAX_BODY
        if i in needed or (not full and sum(lines[k] for k in keep) + lines[i] <= ROOM):
            keep.append(i)
    return [t for i, (_r, t) in enumerate(tables) if i in keep], [t for i, (_r, t) in enumerate(tables) if i not in keep]


def in_supplement(quest_root: Path | str) -> dict[str, str]:
    """``{title: number}`` of the tables of the supplement (:data:`MORE_FILE`)."""
    from . import supplement as _supplement

    return {title.strip(): n for n, title in _MOVED.findall(_supplement.more_tables(quest_root))}


def for_supplement(tables: list[str]) -> str:
    """The text of the supplement's tables, numbered S1, S2, ... (:data:`MORE_FILE`)."""
    return _NUMBERS.sub(lambda m: f"S{1 + int(m.group(1) or 0)}", joined(tables))


def pointer(more: str, body: list[str] | None = None) -> str:
    """The sentence under the body's tables that names each table of ``more`` (:func:`for_supplement`) by its number and
    what it gives, so that a reader who looks for one of them knows it was made and where it is. One that gives what a
    table of the ``body`` gives, at other settings, is named with its settings."""
    from . import supplement as _supplement

    def short(title: str) -> str:
        name, *rest = _SHORT.split(title, maxsplit=1)
        # a colon before one of these is the table's own title ("Per part: ..."); alone, it begins how to read the table
        return (name if rest else name.split(": ", 1)[0]).strip().rstrip(".")

    shown = {short(title_of(t)) for t in body or []}
    named: dict[str, list[str]] = {}  # tables that give the same thing are named once, with all their numbers
    for n, title in _MOVED.findall(more):
        name = short(title)
        if name in shown and (at := _AT.search(title)):
            name += f" at {at.group(1)}"
        named.setdefault(name, []).append(n)
    if not named:
        return ""
    listed = "; ".join(f"{title} (Table{'s' if len(n) > 1 else ''} {', '.join(n)})" for title, n in named.items())
    return f"The supplement (`{_supplement.SHOWN}`) holds {listed}."


def number_at(markdown: str, at: int, tables: int = 1) -> int:
    """The number of the table placed at offset ``at`` of ``markdown``: the one after the numbered table captions before it,
    unless a caption after it already holds that number (then the one after the highest in the paper), so no number
    is used twice. A paper whose tables carry no number gets 1."""
    own = [m.span() for m in _BLOCK.finditer(markdown)]

    def numbers(a: int, b: int) -> list[int]:
        return [int(m.group(1)) for m in _CAPTION.finditer(markdown, a, b)
                if not any(s <= m.start() < e for s, e in own)]

    before, after = numbers(0, at), numbers(at, len(markdown))
    n = max(before, default=0) + 1
    return n if not {*range(n, n + tables)} & {*after} else max([*before, *after]) + 1


#: Sections that are never a place for the table of results: the front matter, the set-up of the study, the introduction, the
#: discussion and what follows the body.
_NOT_RESULTS = re.compile(
    r"\b(?:abstract|summary|key ?words?|index terms|highlights|methods?|methodology|materials|set-?up|approach|procedures?"
    r"|protocol|experimental design|introduction|background|related work|preliminar\w*|discussion|conclusions?|limitations?"
    r"|references?|bibliography|works cited|further reading|acknowledg\w*|appendi\w*|supplement\w*)\b", re.I)
_RESULTS_HEAD = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+)?(?:results?|findings)\b", re.I)


def with_block(markdown: str) -> str:
    """``markdown`` with the placeholder ``{{asked_results}}`` on a line of its own at the end of the section that reports the
    results. That is the section headed Results or Findings, whenever the paper has one (the one with most of FI's value keys
    when several do), even if it holds no key. Only when no section is headed so, the section with most value keys among those
    that are not front matter, set-up, introduction, discussion or back matter. With neither, before the discussion that follows
    the results (else the conclusions, the limitations, the references), else at the end. Nothing is changed when the draft
    holds the block already (:func:`core.paper_facts.place_blocks` takes every earlier one out first)."""
    if _PLACEHOLDER.search(markdown) or _BLOCK.search(markdown):
        return markdown
    from . import best_design_report as _best
    from . import paper_scope as _scope

    sections = [s for s in _scope.split(markdown) if s.index]

    def keys(s: Any) -> int:
        return len(re.findall(r"\{\{(?:v:|calc:|trend:|comparison:)", _scope.text_of(markdown, s)))

    chosen = None
    headed = [s for s in sections if _RESULTS_HEAD.match(s.title)]
    if headed:
        chosen = max(headed, key=lambda s: (keys(s), -s.index))
    else:
        holders = _scope.holds_values(markdown, sections)
        eligible = [s for s in sections if s.index in holders and not _NOT_RESULTS.search(s.title)]
        if eligible:
            chosen = max(eligible, key=lambda s: (keys(s), -s.index))
    if chosen is not None:
        end = chosen.end
        if markdown[:end].rstrip().endswith(_best.BEGIN):  # FI's section begins with its marker, above its heading
            end = markdown.rindex(_best.BEGIN, 0, end)
        head, tail = markdown[:end].rstrip(), markdown[end:].lstrip("\n")
        return head + "\n\n{{asked_results}}\n\n" + tail if tail else head + "\n\n{{asked_results}}\n"
    return _best.insert_before_discussion(markdown, ["{{asked_results}}"])
