"""Results and figures that show nothing are broken, not findings.

After the run, before the paper, from FI's own records (the per-cell record and the figure records the run's plotting
recorder wrote; never from the script's claims):

* a figure panel that draws no data (no line, no bar, no image), and a panel whose every point is at one x although a
  series of it has several (a trend drawn against a column that never varied). Beside other data, a series at one x is a
  finding: the boundary of a map that does not move with the setting on y, the repeats at one setting;
* panels of one figure with different titles that draw exactly the same lines of FI's value of a declared largest or
  smallest (the lines ``fi_extremes.draw`` tags ``fi_extreme:<id>``, same labels and points): one panel per value of a
  setting drawn without ``where``, so each panel shows every panel's lines under a title that says they are its own;
* a reported quantity that is exactly the same at every setting while the study varies its settings and other reported
  quantities do vary (a quantity the simulation does not compute from its inputs).

Only what the analysis reports is judged (a quantity nobody reports is a diagnostic), and a setting echoed back is not a
result. A quantity at its own largest or smallest value for most settings is not a fault: every such case in the stored
studies was right (a floor the plan declares, a result one setting does not move). A quantity the plan expects to stay put (what an invariant, symmetry or second-implementation check measures when
that is one bare name, a check of any other kind whose bare measure the plan does not list as a metric, a declared bound) is
exempt.

A share of runs that is 0 or 1 at every setting is a result ("it never happened"), kept and said as that (:func:`split_flat`).

Only a quantity the plan itself says is estimated from the data (:func:`plan_estimates`: the plan's metrics, the names of a
known value, the metric the run's size is set for) is questioned: sent back, then left
out. Any other flat quantity (a theory value that depends on the fixed design only, a design constant, a count) is kept in the
results and the paper says, from FI's record, that it was identical at all the settings (:func:`kept_note`). So is one the
plan keeps only to check the study, unless a reported result is flat too. The
all-identical case is :mod:`core.flat_output`'s; this is the quantity that is flat while others are not.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import reported_settings as _rs

#: A series is read only when it has at least this many points (a two-point line is a reference line).
MIN_POINTS = 3
#: A quantity is read only when the study has this many settings.
MIN_CELLS = 3


@dataclass
class FigureProblem:
    figure: str
    panel: str
    kind: str  # "empty" | "one_x" | "same_lines"
    detail: str = ""

    def says(self, supplied: list[str] | None = None) -> str:
        where = f"`{self.figure}`" + (f", panel \"{self.panel}\"" if self.panel else "")
        if self.kind == "empty":
            return f"{where} draws no data"
        if self.kind == "same_lines":
            return f"`{self.figure}`: {self.detail}"
        return f"{where} plots {self.detail}, so it shows no trend"


@dataclass
class FigureGap:
    """A series of a drawn figure that has no point at some settings the figure otherwise shows (or has no value there)."""

    figure: str
    panel: str
    series: str
    absent: list[float]  # the x values with no point
    why: str  # "no value" (None / NaN at that x) or "not plotted" (the panel's other series have a point there)

    def says(self) -> str:
        where = f"`{self.figure}`" + (f", panel \"{self.panel}\"" if self.panel else "")
        at = ", ".join(f"{x:g}" for x in self.absent[:8]) + (" ..." if len(self.absent) > 8 else "")
        what = f"the series \"{self.series}\"" if self.series and not self.series.startswith("_") else "a series"
        if self.why == "no value":
            return f"{where}: {what} has no value at x = {at}, so the figure shows no point there"
        return f"{where}: {what} has no point at x = {at}, where the panel's other series do"


@dataclass
class QuantityProblem:
    name: str
    kind: str  # "constant"; "never" | "always": a share of runs, 0 or 1 at every setting; "checking": the plan never reports it (split_flat)
    value: float
    cells: int

    def says(self, supplied: list[str] | None = None) -> str:
        return (f"`{self.name}` is {self.value:g} at every one of the {self.cells} settings although other results "
                "change with them")


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


_DASHED = ("--", ":", "-.", "dashed", "dotted", "dashdot")


def _is_reference(line: Any) -> bool:
    """A recorded line that is a reference drawn on purpose: ``axhline`` / ``axvline``, or a dashed line at one value
    with no markers. A constant drawn with markers is a measured series (each marker is a setting), not a reference."""
    if not isinstance(line, dict):
        return False
    if line.get("kind") in ("hline", "vline"):
        return True
    y = line.get("y")
    return (line.get("kind") == "data" and line.get("linestyle") in _DASHED and isinstance(y, list) and len(y) > 1
            and str(line.get("marker") or "None") in ("None", "none", "", " ")
            and len(_rs._distinct([float(v) for v in y])) == 1)


def _is_markerless_line(line: dict[str, Any]) -> bool:
    """A series drawn as a line with no markers: it runs unbroken between its first and last x, so its few recorded
    points are the corners of the line, not the only places it exists."""
    return (str(line.get("linestyle") or "None") not in ("None", "none", "", " ")
            and str(line.get("marker") or "None") in ("None", "none", "", " "))


def _has_data(panel: Any) -> bool:
    if not isinstance(panel, dict):
        return False
    lines = panel.get("lines") if isinstance(panel.get("lines"), list) else []
    return bool(panel.get("draws_other")) or any(not _is_reference(line) for line in lines)


def _no_point_drawn(panel: Any) -> bool:
    """Every line of results the panel was given has no value at any x (a wrong name read in place of the result): its
    axes, legend and reference lines are there, the data are not."""
    if not isinstance(panel, dict) or panel.get("draws_other"):
        return False
    lines = [line for line in panel.get("lines") or [] if isinstance(line, dict) and not _is_reference(line)]
    return bool(lines) and all(line.get("kind") == "data" and line.get("x") == [] for line in lines)


def _shares_place_with_data(panels: list[Any], i: int) -> bool:
    """Another panel in the same place holds data (a twin axis): the same cell of a grid, or the same box on the figure
    for axes made without a grid."""
    me = panels[i] if isinstance(panels[i], dict) else {}
    keys = [k for k in ("grid", "place") if me.get(k) is not None]
    return bool(keys) and any(j != i and isinstance(p, dict) and any(p.get(k) == me[k] for k in keys) and _has_data(p)
                              for j, p in enumerate(panels))


#: A panel's series are compared point for point only when the longer of the two has at most this many points (a grid of
#: settings, not a curve drawn on a dense axis).
MAX_GRID_POINTS = 12


def _numbers(values: Any) -> list[float]:
    out: list[float] = []
    for v in values if isinstance(values, list) else []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f) and f not in out:
            out.append(f)
    return out


def figure_gaps(records_dir: Path, figures: list[str]) -> list[FigureGap]:
    """Where a series of a figure has no point at a setting: from the figure's own record (``<stem>.seed0.json``), two ways.

    * the line holds a missing value (None / NaN) at an x: matplotlib draws nothing there (``missing_x``, counted by the plot
      recorder from the plotted data);
    * the series' x values are a strict part of another series' x values in the same panel, both few enough to be a grid of
      settings (at most :data:`MAX_GRID_POINTS`): the panel's other series have a point where this one has none.

    A series drawn as a line without markers is continuous between its first and last x, so it has no point only outside
    that span (or at its ``missing_x``). Reference lines are never compared. Nothing here changes the figure or the results; it says what the figure does not show."""
    out: list[FigureGap] = []
    for name in sorted(set(figures)):
        panels = _read(records_dir / f"{Path(name).stem}.seed0.json").get("axes")
        for panel in panels if isinstance(panels, list) else []:
            if not isinstance(panel, dict):
                continue
            lines = [ln for ln in (panel.get("lines") if isinstance(panel.get("lines"), list) else [])
                     if isinstance(ln, dict) and ln.get("kind") == "data" and not _is_reference(ln)]
            title = str(panel.get("title") or "")
            # Compared at 9 significant digits: the same setting written as 0.1 and as np.arange's 0.1000000000000001.
            xs = [{float(f"{v:.9g}") for v in _numbers(ln.get("x"))} for ln in lines]
            for k, ln in enumerate(lines):
                label = str(ln.get("label") or "")
                gone = _numbers(ln.get("missing_x"))
                if gone:
                    out.append(FigureGap(Path(name).name, title, label, gone, "no value"))
                    continue
                if not xs[k] or label.startswith("_"):
                    continue
                lacking: set[float] = set()
                for j, other in enumerate(lines):
                    if j != k and not str(other.get("label") or "").startswith("_") and xs[k] < xs[j] and len(xs[j]) <= MAX_GRID_POINTS:
                        lacking |= xs[j] - xs[k]
                if lacking and _is_markerless_line(ln):
                    # a line without markers is continuous between its ends: it lacks only what lies outside them
                    lacking = {v for v in lacking if v < min(xs[k]) or v > max(xs[k])}
                if lacking:
                    out.append(FigureGap(Path(name).name, title, label, sorted(lacking), "not plotted"))
    return out


def gap_note(gaps: list[FigureGap]) -> str:
    """For the writer: where a figure has no point, and what that means for the sentences about it."""
    shown = "; ".join(g.says() for g in gaps[:6])
    return (f"Where the figures show no point: {shown}. Do not say a figure shows, confirms or reaches a value at those "
            "settings, and do not write \"as shown in Figure N\" for them: where the results hold the value, give it in the text or a "
            "table; where they do not, say it was not computed; and say in the caption which settings the figure has no "
            "point for.")


def figure_problems(records_dir: Path, figures: list[str]) -> list[FigureProblem]:
    """The empty panels and the single-x series of the figures in ``figures`` (file names), from their records."""
    out: list[FigureProblem] = []
    for name in sorted(set(figures)):
        stem = Path(name).stem
        main, lines = _read(records_dir / f"{stem}.json"), _read(records_dir / f"{stem}.seed0.json")
        panels = lines.get("axes") if isinstance(lines.get("axes"), list) else []
        shown = main.get("axes") if isinstance(main.get("axes"), list) else []
        if not panels and not shown:
            continue
        # Only when no panel of the figure shows a point: one such panel beside others with data can be a result with no
        # value there (the caption says that panel draws nothing).
        given = [p for p in panels if isinstance(p, dict) and (p.get("lines") or p.get("draws_other"))]
        none_drawn = bool(given) and all(_no_point_drawn(p) for p in given)
        for i, panel in enumerate(panels or [{} for _ in shown]):
            labelled = shown[i] if i < len(shown) and isinstance(shown[i], dict) else {}
            title = str(panel.get("title") or labelled.get("title") or "")
            named = bool(title or panel.get("xlabel") or panel.get("ylabel") or labelled.get("xlabel"))
            drawn = panel.get("lines") if isinstance(panel.get("lines"), list) else []
            # A panel that only holds a legend (shared by the other panels) is not empty.
            if (not drawn and not labelled.get("series") and not panel.get("draws_other") and not panel.get("legend")
                    and named):
                out.append(FigureProblem(Path(name).name, title, "empty"))
                continue
            if none_drawn and drawn and named:
                out.append(FigureProblem(Path(name).name, title, "empty"))
                continue
            # A panel whose only lines are reference lines (a threshold, a known value) holds no result: the axes are
            # there and the data are not. Read from the lines themselves, since an unlabelled data line is not among the
            # labelled series; and not when another panel sits in the same place (a twin axis carries the data).
            if (drawn and all(_is_reference(line) for line in drawn) and not panel.get("draws_other") and named
                    and not _shares_place_with_data(panels, i)):
                out.append(FigureProblem(Path(name).name, title, "empty"))
                continue
            if panel.get("draws_other") or len(_rs._distinct([v for line in drawn if not _is_reference(line)
                                                             for v in _numbers(line.get("x"))])) > 1:
                continue
            for line in drawn:
                x, y = line.get("x"), line.get("y")
                if line.get("kind") != "data" or not isinstance(x, list) or len(x) < MIN_POINTS or not isinstance(y, list):
                    continue
                if len(_rs._distinct([float(v) for v in x])) == 1 and len(_rs._distinct([float(v) for v in y])) > 1:
                    label = str(line.get("label") or "")
                    out.append(FigureProblem(Path(name).name, title, "one_x",
                                             f"{len(x)} points all at x = {float(x[0]):g}"
                                             + (f" ({label})" if label and not label.startswith("_") else "")))
        out.extend(_same_fi_lines(Path(name).name, panels, shown))
    return out


#: The tag ``fi_extremes.draw`` gives each line it draws (:data:`core.extremes.GID_PREFIX`), kept by the plot recorder.
FI_LINE_TAG = "fi_extreme:"


def _fi_lines(panel: dict[str, Any]) -> tuple[Any, ...]:
    """The lines of FI's values a panel draws, as a comparable set: tag, label and points of each."""
    lines = panel.get("lines") if isinstance(panel.get("lines"), list) else []
    return tuple(sorted(json.dumps([ln.get("gid"), ln.get("label"), ln.get("x"), ln.get("y")], sort_keys=True, default=str)
                        for ln in lines if isinstance(ln, dict) and str(ln.get("gid") or "").startswith(FI_LINE_TAG)))


def _in_view(panel: dict[str, Any], drawn: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """Which points of its lines of FI's values, and which ends of their y error bars, lie inside the panel's saved axis
    limits: two panels that show the same ones show the same lines, and a zoom or an inset does not. Limits stretched by
    the panel's own other data hide nothing. ``None`` when the limits were not recorded: what it shows is not known."""
    limits = panel.get("data_limits") if isinstance(panel.get("data_limits"), dict) else {}
    box = []
    for axis in ("x", "y"):
        pair = _numbers(limits.get(axis))
        if len(pair) != 2:
            return None
        box.append((min(pair) - 1e-9 * abs(min(pair)), max(pair) + 1e-9 * abs(max(pair))))

    def inside(value: Any, span: tuple[float, float]) -> bool:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return True
        return not math.isfinite(v) or span[0] <= v <= span[1]

    bars: dict[str, list[Any]] = {}  # the bar ends of each line, by the name the recorder gives both
    recorded = panel.get("errorbars")
    for bar in recorded if isinstance(recorded, list) else []:
        if isinstance(bar, dict) and bar.get("line"):
            bars.setdefault(str(bar["line"]), []).extend(
                v for ends in (bar.get("lo"), bar.get("hi")) if isinstance(ends, list) for v in ends)
    view: list[Any] = []
    for text in drawn:
        _gid, label, xs, ys = json.loads(text)
        points = zip(xs if isinstance(xs, list) else [], ys if isinstance(ys, list) else [])
        view.append((tuple(inside(x, box[0]) and inside(y, box[1]) for x, y in points),
                     tuple(inside(v, box[1]) for v in bars.get(str(label), []))))
    return tuple(view)


def _same_fi_lines(figure: str, panels: list[Any], shown: list[Any]) -> list[FigureProblem]:
    """Panels of one figure that draw exactly the same lines of FI's values (two or more lines: one line is never split by
    a setting) under different titles, on the same scales, showing the same part of them (a zoom or an inset is another
    view, :func:`_in_view`) and recorded in different places (a twin axis is one panel): one problem per such set of
    panels. Read from the lines the figure record holds, never from what the titles say."""
    found: dict[tuple[Any, ...], dict[str, str]] = {}
    for i, panel in enumerate(panels):
        if not isinstance(panel, dict):
            continue
        drawn = _fi_lines(panel)
        if len(drawn) < 2:
            continue
        recorded = [panel.get(k) for k in ("grid", "place") if panel.get(k) is not None]
        if not recorded:  # where the panel sits was not recorded: not shown to be a panel of its own
            continue
        view = _in_view(panel, drawn)
        if view is None:  # nor was how much of the lines it shows
            continue
        labelled = shown[i] if i < len(shown) and isinstance(shown[i], dict) else {}
        title = str(panel.get("title") or labelled.get("title") or "")
        key = (drawn, str(panel.get("xscale") or "linear"), str(panel.get("yscale") or "linear"), view)
        found.setdefault(key, {}).setdefault(json.dumps(recorded, default=str), title)  # a twin axis: the same panel
    out: list[FigureProblem] = []
    for (drawn, _xs, _ys, _view), by_place in found.items():
        titles = list(dict.fromkeys(by_place.values()))
        if len(titles) < 2 or not all(titles):
            continue
        metrics = sorted({str(json.loads(d)[0])[len(FI_LINE_TAG):] for d in drawn})
        named = ", ".join(f"\"{t}\"" for t in titles[:4]) + (" ..." if len(titles) > 4 else "")
        out.append(FigureProblem(figure, titles[0], "same_lines",
                                 f"the panels {named} draw the same {len(drawn)} lines of FI's values of "
                                 + ", ".join(f"`{m}`" for m in metrics)
                                 + " although their titles differ, so each panel shows lines that are not its own"))
    return out


def _means(cells: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Each returned quantity's mean at every setting, only for those every setting returned."""
    names = set.intersection(*[set(c["metrics"]) for c in cells]) if cells else set()
    return {n: [sum(c["metrics"][n]) / len(c["metrics"][n]) for c in cells] for n in sorted(names)}


def keys_in(value: Any) -> set[str]:
    """Every dictionary key, at any depth, of what the analysis reported."""
    out: set[str] = set()
    if isinstance(value, dict):
        for k, v in value.items():
            out.add(str(k))
            out |= keys_in(v)
    elif isinstance(value, list):
        for v in value[:300]:
            out |= keys_in(v)
    return out


def quantity_problems(cells: list[dict[str, Any]], reported: set[str], exempt: set[str] | frozenset[str] = frozenset(),
                      protocol: dict[str, Any] | None = None) -> list[QuantityProblem]:
    """The constant quantities among those the analysis reported (``reported``: the keys it printed or wrote).
    A number per run is judged over the settings and a number per value over the settings and values, each over the records
    that hold it (:func:`core.in_run.groups`). With the ``protocol``, what its record says stays put at these settings
    (:func:`expected_by_record`, read over each group's own records) is not judged."""
    from . import in_run as _in_run

    # each group is judged and exempted over its own records: a group that lacks a check's number does not take the
    # exemption from a group whose every record holds it at the check's answer
    return [q for group in _in_run.groups(cells)
            for q in _quantity_problems_in(group, reported, set(exempt) | (expected_by_record(cells, protocol, group)
                                                                            if protocol is not None else set()))]


def _quantity_problems_in(cells: list[dict[str, Any]], reported: set[str], exempt: set[str] | frozenset[str]
                          ) -> list[QuantityProblem]:
    varying = _rs._varying(cells)
    seen: dict[str, set[str]] = {}
    for c in cells:   # the values compared inside each run vary a record too, numbers or not (a procedure)
        for k, v in (c.get("level") or {}).items():
            seen.setdefault(str(k), set()).add(str(v))
    for k, vs in seen.items():
        if len(vs) > 1:
            varying.setdefault(k, sorted(vs))  # type: ignore[arg-type]
    if len(cells) < MIN_CELLS or not varying:
        return []
    means = {n: v for n, v in _means(cells).items() if all(math.isfinite(x) for x in v)}
    axes = list(varying)

    def is_reported(name: str) -> bool:
        return any(name == k or _rs.names_setting(name, k) or _rs.names_setting(k, name) for k in reported)

    kept = {n: v for n, v in means.items()
            if n not in exempt and is_reported(n) and not any(_rs.names_setting(n, a) for a in axes)}
    moving = [n for n, v in kept.items() if len(_rs._distinct(v)) > 1]
    out: list[QuantityProblem] = []
    for name, values in kept.items():
        distinct = _rs._distinct(values)
        if len(distinct) == 1 and moving:
            out.append(QuantityProblem(name, "constant", distinct[0], len(values)))
    return out


#: The kinds of check whose measured quantity is expected to be the same everywhere (a worst violation of an invariant).
_EXPECTED_KINDS = ("invariant", "symmetry", "second_implementation")
#: The kinds of check whose measured quantity is a value the plan expects to learn from the data (a special case, a published value).
_MEASURED_KINDS = ("special_case", "published_value")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def _same_value(a: Any, b: Any) -> bool:
    if (isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return str(a).strip().lower() == str(b).strip().lower()


def _is_off(value: Any) -> bool:
    """A numeric 0 (no noise, no spread): the axis switched off."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0


def _runs_on_fixed_inputs(oracle: dict[str, Any], protocol: dict[str, Any] | None) -> bool:
    """Whether a check's ``case`` names a value of a study axis (``grid`` or ``in_each_run``) that the axis does not run: the
    check then runs on its own fixed inputs, not on a setting of the study, and what it measures is the same whatever the
    setting. So does a case that gives one of the plan's ``constants`` another value: the study runs at the plan's value only
    (a printed value checked at the wavelength of its source, in a study at one wavelength). A case that is one of the study's
    settings (each axis it names at a value the axis runs), one with no case, and one that names neither are not. One exception, an added rule and not a derived fact: a 0 on an axis whose values are all
    above 0 (``nsr = 0`` beside 0.01 to 0.2) is that axis switched off, the noise-free end of the study itself, and the
    estimate it measures there is still computed by the study's own pipeline (``ea_est``); it is not told apart from a
    setting."""
    p = protocol if isinstance(protocol, dict) else {}
    if not isinstance(oracle.get("case"), dict):
        return False
    from . import oracle_check as _oracle

    # A check at several settings runs on its own inputs when none of them is a setting of the study.
    return all(_is_no_setting(case, p) for case in _oracle.readings_of(oracle, p) or [oracle["case"]])


def _is_no_setting(case: dict[str, Any], p: dict[str, Any]) -> bool:
    """:func:`_runs_on_fixed_inputs` of one setting."""
    constants = p.get("constants")
    if any(k in case and not isinstance(v, (dict, list, tuple)) and not _same_value(case[k], v) and not _is_off(case[k])
           for k, v in (constants.items() if isinstance(constants, dict) else ())):
        return True
    for block in ("grid", "in_each_run"):
        axes = p.get(block)
        for axis, values in (axes.items() if isinstance(axes, dict) else ()):
            if axis not in case or not isinstance(values, (list, tuple)) or any(_same_value(case[axis], v) for v in values):
                continue
            numbers = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if _is_off(case[axis]) and numbers and len(numbers) == len(values) and all(v > 0 for v in numbers):
                continue
            return True
    return False


def expected_constants(protocol: dict[str, Any] | None, design: dict[str, Any] | None = None) -> set[str]:
    """Names the plan itself expects to stay put: what a check of an invariant, a symmetry or a second implementation measures
    when the measure IS that one bare name (``bh_scipy_disagree``); what a special-case or published-value check measures when
    that is one bare name and the check runs on its own fixed inputs, a case that is no setting of the study
    (:func:`_runs_on_fixed_inputs`: ``bh_fixed_rejections`` at ``m = 4`` when the study runs ``m`` at 20, 200 and 2000), unless
    the plan lists the name as an estimate of its own; the keys of the plan's declared bounds or limits; and a metric the plan
    says can honestly sit on its bound (the design's ``result_assertions`` entry for it says ``may_equal_bound: true``: a
    rare event that did not happen in a small pilot, no failures). A name that is only
    an operand of a measure's expression (``abs(Ea_hat - Ea_polyfit)``) is not exempt: what the check measures is the
    expression, and ``Ea_hat`` in it is still the plan's own estimate."""
    out = _check_constants(protocol)
    from . import plausibility as _plausibility

    marked = [a.path for a in _plausibility.parse_assertions(design if isinstance(design, dict) else {}) if a.may_equal_bound]
    for m in (protocol or {}).get("metrics") or [] if isinstance(protocol, dict) else []:
        if isinstance(m, dict) and m.get("id") and any(_plausibility._matches(path, str(m["id"])) for path in marked):
            out.add(str(m["id"]))
    for key in ("bounds", "limits"):
        block = (protocol or {}).get(key) if isinstance(protocol, dict) else None
        if isinstance(block, dict):
            out |= {str(k) for k in block}
    out |= _declared_references(protocol)
    return out


def _check_constants(protocol: dict[str, Any] | None) -> set[str]:
    """What a declared check measures when the plan expects it to stay put: the bare-name measure of an invariant, symmetry or
    second-implementation check, and of a special-case or published-value check on its own fixed inputs that the plan does
    not list as an estimate of its own (the check part of :func:`expected_constants`)."""
    from . import oracle_check as _oracle

    own = _own_estimates(protocol)
    out: set[str] = set()
    for o in _oracle.declared(protocol):
        measure = str(o.get("measure") or "").strip()
        if not _IDENT.fullmatch(measure):
            continue
        kind = _oracle.kind_of(o)
        if kind in _EXPECTED_KINDS or (kind in _MEASURED_KINDS and measure not in own and _runs_on_fixed_inputs(o, protocol)):
            out.add(measure)
    return out


def expected_by_record(cells: list[dict[str, Any]], protocol: dict[str, Any] | None,
                       records: list[dict[str, Any]] | None = None) -> set[str]:
    """Names the plan's own record says stay put, read with the run's settings (``cells``):

    * a declared result whose ``depends_on`` (a list, empty too) names none of the settings that vary: the study's ``grid`` and
      ``in_each_run`` axes (:func:`core.contract.varied_settings`) and every setting whose value differs between the run's
      settings (a search varies its settings without a grid). The plan says it does not change with them;
    * the bare-name measure of a declared known-answer check (``special_case`` / ``published_value``) whose value is, in every
      run at every setting that returned it, the check's own expected value within its own tolerance
      (:func:`core.oracle_check.limit_of`): a constant equal to the answer the plan expects is that answer, not a result that
      shows nothing. Read over the records that hold it: a check's number returned by the grid's settings and not by the
      records of each compared value was judged as missing there, and a correct study was sent back for it;
    * a declared result whose every recorded value is the value of the plan's own formula for it
      (:func:`core.reference_values.formula_values`): it is as flat as the formula the plan states. A result that is only
      compared with a formula and does not reach it is judged like any other.

    ``records`` (default ``cells``) are the records a check's number is read from, for one group of them; which settings
    vary is always read over all of ``cells``."""
    from . import contract as _contract
    from . import in_run as _in_run
    from . import oracle_check as _oracle
    from . import reference_values as _reference_values

    p = protocol if isinstance(protocol, dict) else {}
    varied = set(_contract.varied_settings(p))
    seen: dict[str, set[str]] = {}
    for c in cells:
        for k, v in (c.get("cell") or {}).items():
            seen.setdefault(str(k), set()).add(json.dumps(v, sort_keys=True, default=str))
    varied |= {k for k, vs in seen.items() if len(vs) > 1}
    out: set[str] = _reference_values.formula_values(p, cells if records is None else records)
    for m in p.get("metrics") if isinstance(p.get("metrics"), list) else []:
        dep = m.get("depends_on") if isinstance(m, dict) else None
        if isinstance(m, dict) and m.get("id") and isinstance(dep, list) and not varied & {str(d) for d in dep}:
            out.add(str(m["id"]))
    for o in _oracle.declared(p):
        measure = str(o.get("measure") or "").strip()
        if not (_IDENT.fullmatch(measure) and _oracle.kind_of(o) in _MEASURED_KINDS):
            continue
        expected, limit, _mode = _oracle.limit_of(o)
        held_in = cells if records is None else records
        if expected is None or limit is None or not held_in:
            continue
        # each group of records (core/in_run.py::groups) that holds the measure holds it in every record: a measure
        # missing from some records of a group is not read as that group's constant
        held = [g for g in _in_run.groups(held_in) if any(measure in (c.get("metrics") or {}) for c in g)]
        if not held or any(measure not in (c.get("metrics") or {}) for g in held for c in g):
            continue
        runs = [c["metrics"][measure] for g in held for c in g]
        if all(isinstance(r, list) and r and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                                                   and abs(x - expected) <= limit for x in r) for r in runs):
            out.add(measure)
    return out


def _declared_references(protocol: dict[str, Any] | None) -> set[str]:
    """The names the plan declares with the role ``reference`` (a theory or reference value, a declared result or a derived
    one): the same at every setting by design, so never a result that shows nothing. A result the plan only compares with a
    formula is not one (:func:`core.contract.settled_role`).
    Read from the declared role (:func:`core.contract.raw_roles` for a result, the entry's ``role`` for a derived one), not
    from the name."""
    from . import contract as _contract

    p = protocol if isinstance(protocol, dict) else {}
    out = {n for n, role in _contract.raw_roles(p).items() if role == "reference"}
    for d in p.get("derived") if isinstance(p.get("derived"), list) else []:
        if isinstance(d, dict) and d.get("id") and d.get("role") == "reference":
            out.add(str(d["id"]))
    return out


def _own_estimates(protocol: dict[str, Any] | None) -> set[str]:
    """The names the plan lists as estimates itself: each metric's id, the names of a metric's declared known value (its
    estimate, its standard error, the two ends of its interval) and the metric the run's size is set for."""
    p = protocol if isinstance(protocol, dict) else {}
    out: set[str] = set()
    for m in p.get("metrics") if isinstance(p.get("metrics"), list) else []:
        if not isinstance(m, dict):
            continue
        if m.get("id"):
            out.add(str(m["id"]))
        known = m.get("known_value")
        if isinstance(known, dict):
            out |= {str(known[k]) for k in ("estimate", "standard_error") if known.get(k)}
            out |= {str(v) for v in known.get("interval") or [] if v}
    precision = p.get("precision")
    if isinstance(precision, dict) and precision.get("metric"):
        out.add(str(precision["metric"]))
    return out


def plan_estimates(protocol: dict[str, Any] | None) -> set[str]:
    """Names the frozen plan says are estimated or measured from the trials, from fields it already has: what it lists itself
    (:func:`_own_estimates`) and what a special-case or published-value check measures when that is one bare name (an
    expression is not a name) and the check's case is a setting of the study or names none; a check on its own fixed inputs
    measures a constant (:func:`expected_constants`). A theory value, a design constant or a count is not among them."""
    from . import oracle_check as _oracle

    out = _own_estimates(protocol)
    for o in _oracle.declared(protocol):
        measure = str(o.get("measure") or "").strip()
        if _oracle.kind_of(o) in _MEASURED_KINDS and _IDENT.fullmatch(measure) and not _runs_on_fixed_inputs(o, protocol):
            out.add(measure)
    return out


def _depends_on_settings(protocol: dict[str, Any] | None) -> set[str]:
    """The plan's results that it says depend on at least one setting (a non-empty ``depends_on``): a name the plan also gives
    a check is still the plan's estimate."""
    p = protocol if isinstance(protocol, dict) else {}
    return {str(m["id"]) for m in p.get("metrics") if isinstance(m, dict) and m.get("id")
            and isinstance(m.get("depends_on"), list) and m["depends_on"]} if isinstance(p.get("metrics"), list) else set()


def _shares(protocol: dict[str, Any] | None) -> set[str]:
    """The plan's results that are the share of runs in which something happens: a metric of kind ``proportion`` (a mean on a
    scale from 0 to 1 is not one: stuck at 0 or 1 it counts nothing)."""
    metrics = protocol.get("metrics") if isinstance(protocol, dict) else None
    return {str(m["id"]) for m in metrics if isinstance(m, dict) and m.get("id") and m.get("kind") == "proportion"
            } if isinstance(metrics, list) else set()


def split_flat(quantities: list[QuantityProblem], protocol: dict[str, Any] | None
               ) -> tuple[list[QuantityProblem], list[QuantityProblem]]:
    """``(judged, kept)``: a flat quantity is judged (sent back, then left out) only when the plan says it is estimated from
    the data (:func:`plan_estimates`, the same name matching as for a setting); any other flat quantity is kept and stated in
    the paper from FI's record. A theory value, a design constant and a count are flat by nature, and a name the plan
    never ties to the data is not a name FI can say is wrong. A name matched only to what a check measures and the plan
    expects to stay put (:func:`_check_constants`: the difference between two implementations) is not judged either: the
    exemption took the exact name only, so a code that reported two variants of such a difference was sent back for them.
    A share of runs that is 0 or 1 at every setting is kept too: "it never happened" (or always did) is what the runs
    found, and it is said as that; the checks against known answers judge whether the code can see it happen.

    The rule for sending a finished run back is whether a reported number would be wrong. So a flat quantity the plan keeps
    only to check the study (:func:`_only_for_checking`) is kept too (kind ``checking``) and said for what it is, evidence of
    nothing, unless a reported result is flat as well: the simulation then ignores its settings where it matters, and both
    are judged."""
    def among(name: str, names: set[str]) -> bool:
        return any(name == n or _rs.names_setting(name, n) or _rs.names_setting(n, name) for n in names)

    named, shares = plan_estimates(protocol) - (_check_constants(protocol) - _depends_on_settings(protocol)), _shares(protocol)
    metrics = protocol.get("metrics") if isinstance(protocol, dict) else None
    own = {str(m.get("id")) for m in metrics if isinstance(m, dict)} - shares if isinstance(metrics, list) else set()
    quantities = [replace(q, kind="always" if q.value else "never")
                  if q.kind == "constant" and q.value in (0, 1) and q.name in shares else q for q in quantities]
    seen = {q.name for q in quantities if q.kind in ("never", "always")}
    # the ends of such a share's interval are as flat as the share: neither a fault nor worth a word of their own
    quantities = [q for q in quantities if q.name in shares or q.name in own or not among(q.name, seen - {q.name})]
    # an end at 0 or 1 of a share that does vary (a lower end of 0) is no fault, and says nothing of what happened
    ends = {q.name for q in quantities if q.value in (0, 1) and q.name not in shares | own and among(q.name, shares)}
    judged = [q for q in quantities if q.name not in seen | ends and among(q.name, named)]
    checking = _only_for_checking(protocol)
    if judged and all(among(q.name, checking) and not among(q.name, named - checking) for q in judged):
        quantities = [replace(q, kind="checking") if q in judged else q for q in quantities]
        judged = []
    return judged, [q for q in quantities if q not in judged]


def _only_for_checking(protocol: dict[str, Any] | None) -> set[str]:
    """The results the plan keeps for checking and never reports (:func:`core.refinement_check.not_findings`), without one
    that a reported derived quantity or a comparison is worked out from (a fault in that one is in a reported number),
    without one the plan reports all the same (a table shows it or chooses by it, it answers something the topic asks for,
    or the run's size is set for it), and without one the plan says depends on a setting while giving it no role itself
    (FI only infers that it is a check)."""
    from . import refinement_check as _refinement

    p = protocol if isinstance(protocol, dict) else {}
    given = {str(m["id"]) for m in _entries(p.get("metrics")) if m.get("id") and m.get("role")}
    out = _refinement.not_findings(p) - (_depends_on_settings(p) - given)
    unreported = out | {str(d["id"]) for d in _entries(p.get("derived"))
                        if d.get("id") and d.get("role") in ("diagnostic", "timing", "reference")}
    used = [d.get("inputs") for d in _entries(p.get("derived")) if str(d.get("id")) not in unreported]
    used += [_entries(p.get("comparisons")), _entries(p.get("tables"))]
    answers, precision = p.get("dependent_map"), p.get("precision")
    used += [a.get("by") for a in answers.values() if isinstance(a, dict)] if isinstance(answers, dict) else []
    used += [precision.get("metric")] if isinstance(precision, dict) else []
    return out - set(re.findall(r"[^\W\d]\w*", json.dumps(used, default=str, ensure_ascii=False)))


def _entries(value: Any) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _same(figures: list[FigureProblem]) -> list[FigureProblem]:
    return [p for p in figures if p.kind == "same_lines"]


def directive(figures: list[FigureProblem], quantities: list[QuantityProblem]) -> str:
    """What to tell the repair: plain, naming each figure and quantity. The instruction is the last thing in it."""
    lines = [f"- {p.says()}" for p in (*quantities[:6], *figures[:6])]
    same, nothing = _same(figures), [p for p in figures if p.kind != "same_lines"] or quantities
    head = ("some of it shows nothing or shows lines that are not its own" if same and nothing else
            "some of it shows lines that are not its own" if same else "some of it shows nothing")
    text = f"FI looked at what the run produced, and {head}:\n" + "\n".join(lines)
    if quantities:
        text += ("\n\nThe plan says each quantity named above is estimated from the trials' data: compute it from this trial's "
                 "data as the plan defines it (no fixed number, no clamp).")
    if [p for p in figures if p.kind != "same_lines"]:
        text += ("\n\nDraw each panel from the saved results (every panel needs data, each point at the setting it was run at); "
                 "a panel with nothing to show is removed, not left empty.")
    if same:
        text += ("\n\nA panel drawn for one value of a setting gets only its own lines of FI's values: call "
                 "fi_extremes.draw(ax, <id>, x=<setting along x>, where={<the panel's setting>: <its value>}) for that panel.")
    return text + " Change nothing else."


def kept_says(q: QuantityProblem) -> str:
    """One kept flat quantity, in plain words, from FI's own record of the trials."""
    if q.kind in ("never", "always"):
        return f"`{q.name}` was {q.value:g} at all {q.cells} settings: what it counts happened in {'every run' if q.value else 'no run'}"
    return f"`{q.name}` was identical ({q.value:g}) at all {q.cells} settings"


def kept_note(kept: list[QuantityProblem]) -> str:
    """For the writer: flat quantities the plan does not say are estimated from the data stay in the results; the paper
    says what FI saw."""
    seen, flat = [q for q in kept if q.kind in ("never", "always")], [q for q in kept if q.kind == "constant"]
    checking = [q for q in kept if q.kind == "checking"]
    said = [_checking_note(checking)] if checking else []
    if seen:
        said.append(f"FI's record of the trials shows that {'; '.join(kept_says(q) for q in seen[:6])}. That is a result: report "
                    "it with the number of runs it rests on, and claim it for these runs only (more runs, or other settings, "
                    "could still show it otherwise).")
    return " ".join(said + ([_flat_note(flat)] if flat else []))


def _checking_note(kept: list[QuantityProblem]) -> str:
    one = len(kept) == 1
    return (f"FI's record of the trials shows that {'; '.join(kept_says(q) for q in kept[:6])}. The plan keeps "
            f"{'it' if one else 'them'} only to check the study and does not report {'it' if one else 'them'}, so the results "
            f"stand; but FI has not shown that {'it' if one else 'they'} can come out any other way. Do not give "
            f"{'it' if one else 'them'} as evidence that the results are right; where {'it is' if one else 'they are'} "
            "mentioned, say what the record shows, as stated here.")


def _flat_note(kept: list[QuantityProblem]) -> str:
    shown = "; ".join(kept_says(q) for q in kept[:6])
    one = len(kept) == 1
    return (f"FI's record of the trials shows that {shown}. The plan does not say {'it is' if one else 'they are'} estimated from "
            f"the data, so {'it stays' if one else 'they stay'} in the results. Say plainly, beside those results, "
            f"what the record shows of {'it' if one else 'each of them'}, as stated here.")


def plain_note(figures: list[FigureProblem], quantities: list[QuantityProblem]) -> str:
    same, nothing = _same(figures), [p for p in figures if p.kind != "same_lines"] or quantities
    what = ("show nothing, or the same lines in panels with different titles, in places" if same and nothing else
            "show the same lines in panels with different titles" if same else "show nothing in places")
    return f"the run's results {what} (" + "; ".join(p.says() for p in (*quantities[:3], *figures[:3])) + ")"


def writer_note(figures: list[FigureProblem], quantities: list[QuantityProblem]) -> str:
    gone = []
    names = sorted({f"`{p.figure}`" for p in figures})
    if quantities:
        gone.append(("the quantities " if len(quantities) > 1 else "the quantity ") + ", ".join(f"`{q.name}`" for q in quantities[:6]))
    if figures:
        gone.append(("the figures " if len(names) > 1 else "the figure ") + ", ".join(names))
    said = " and ".join(gone)
    said = said[:1].upper() + said[1:]  # not str.capitalize(): it lowercases the names of the files and quantities
    many = len(gone) > 1 or len(quantities) > 1 or len(names) > 1
    return (f"{plain_note(figures, quantities)}. {said} {'are' if many else 'is'} "
            "left out of the results. Do not report, describe or quote anything from "
            f"{'them' if len(gone) > 1 or len(quantities) + len({p.figure for p in figures}) > 1 else 'it'}: say plainly, in the "
            f"discussion, that it was left out because {_why_left_out(figures, quantities)}.")


def _why_left_out(figures: list[FigureProblem], quantities: list[QuantityProblem]) -> str:
    same, nothing = _same(figures), [p for p in figures if p.kind != "same_lines"] or quantities
    if not same:
        return "it showed nothing"
    said = "its panels drew the same lines of FI's values under titles that name different settings"
    return f"it showed nothing or {said}" if nothing else said
