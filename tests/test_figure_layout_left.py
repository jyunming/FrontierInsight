"""A figure layout the study's own script left unreadable (legends of two panels over each other, panels squeezed to
slivers) is measured on the drawn figure, and a finding the run left as drawn goes to the redraw from the saved numbers."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from core.engine import _figure_overlap_findings
from core.engine_base import FIGURE_LAYOUT_MARK, _figure_layout_notes, _own_figure_note
from tests.test_figure_labels import STATE, _engine, _replot, _state
from tests.test_plot_style import _layout_records

FIG = STATE["figures"][0]  # the one figure the shared fixture quest holds

# Two panels side by side, each with a long legend of 8 entries set under it (constrained layout, log x axis of 3 values).
# The font is the one matplotlib ships, so the picture is the same on every machine (a wider font squeezed nothing: the layout gave up).
TWO_PANELS = (
    "import matplotlib.pyplot as plt\n"
    "plt.rcParams['font.sans-serif'] = ['DejaVu Sans']\n"
    "def draw(name, loc, **kw):\n"
    "    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), layout='constrained')\n"
    "    for ax in axes:\n"
    "        for k in range(8):\n"
    "            ax.plot([0.001, 0.01, 0.1], [k, k + 1, k + 2], label='Number of doses given to each, D = %d' % k)\n"
    "        ax.set_xscale('log'); ax.set_xlabel('dose level'); ax.set_title('form')\n"
    "        ax.legend(fontsize='x-small', loc=loc, **kw)\n"
    "    fig.savefig(name)\n"
    "draw('squeezed.png', 'upper center', ncols=2, bbox_to_anchor=(0.5, -0.16))\n"
    "draw('sound.png', 'best')\n"
)


def test_legends_of_two_panels_over_each_other_and_a_sliver_panel_are_found_on_the_drawn_figure(tmp_path) -> None:
    layout = _layout_records(tmp_path, TWO_PANELS)
    checks = [f["check"] for f in layout("squeezed")]
    assert "legend_overlap" in checks and "panel_too_small" in checks
    assert all(f["share"] < 0.5 for f in layout("squeezed") if f["check"] == "panel_too_small")
    # The same panels with their legends inside: nothing of the new kind.
    assert not {"legend_overlap", "panel_too_small"} & {f["check"] for f in layout("sound")}


def test_a_panel_of_a_fixed_shape_is_not_a_sliver(tmp_path) -> None:
    """An image or a map keeps its shape, so it fills less of its cell by design."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt, numpy as np\n"
        "fig, axes = plt.subplots(1, 3, figsize=(12, 3), layout='constrained')\n"
        "axes[0].imshow(np.random.rand(20, 4)); axes[1].plot([0, 1], [0, 1]); axes[2].plot([0, 1], [1, 0])\n"
        "fig.colorbar(axes[0].images[0], ax=axes[0]); fig.savefig('shape.png')\n"
    ))
    assert "panel_too_small" not in {f["check"] for f in layout("shape")}


def _record(layout: list[dict]) -> dict:
    return {"axes": [], "layout": layout}


def test_the_new_findings_are_told_in_plain_words() -> None:
    state = _state({"f.png": _record([
        {"check": "legend_overlap", "legend": ["a", "b"], "over": ["c"], "share": 0.3},
        {"check": "panel_too_small", "axes_title": "form", "share": 0.13}])}, None)
    first, second = _figure_overlap_findings(state)  # type: ignore[arg-type]
    assert "drawn over the legend of another panel" in first
    assert 'the panel "form" is squeezed to 13%' in second


def test_a_layout_finding_left_as_drawn_goes_to_the_redraw_from_the_saved_numbers_once(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    left = _record([{"check": "panel_too_small", "axes_title": "form", "share": 0.13}])
    state: dict[str, Any] = {**STATE, **_state({FIG: left}, None), "figure_overlap_repaired": True}

    async def chat(prompt: str, **kw: Any) -> str:
        return "# P\n\nBody.\n"

    eng._chat = chat  # type: ignore[method-assign]
    out = asyncio.run(eng._node_write(state))  # type: ignore[arg-type]
    assert len(out["refine_layout"]) == 1 and out["refine_layout"][0].endswith(FIGURE_LAYOUT_MARK)
    assert out["figure_labels_redrawn"] is True
    assert eng._route_after_write({**state, **out}) == "replot"  # type: ignore[arg-type]
    # Once: a later draft does not hand it over again.
    again = asyncio.run(eng._node_write({**state, **out, "refine_layout": []}))  # type: ignore[arg-type]
    assert again["refine_layout"] == []


def test_a_figure_with_nothing_left_is_not_redrawn(tmp_path: Path) -> None:
    eng = _engine(tmp_path)

    async def chat(prompt: str, **kw: Any) -> str:
        return "# P\n\nBody.\n"

    eng._chat = chat  # type: ignore[method-assign]
    state: dict[str, Any] = {**STATE, **_state({FIG: _record([])}, None)}
    assert _figure_layout_notes(state) == []  # type: ignore[arg-type]
    out = asyncio.run(eng._node_write(state))  # type: ignore[arg-type]
    assert out["refine_layout"] == [] and "figure_labels_redrawn" not in out


def test_a_layout_note_the_redraw_could_not_carry_out_is_not_a_readers_request(tmp_path: Path) -> None:
    eng = _engine(tmp_path)
    note = f"figures/{FIG}: the panel is squeezed to 13% of the room its place gives it " + FIGURE_LAYOUT_MARK
    assert _own_figure_note(note) and not _own_figure_note("Put figure 2 above figure 1")
    out, _ = _replot(eng, "raise SystemExit(3)", [note])
    assert out["layout_missed"] == [] and out["layout_not_redrawn"] == []


# Two panels with long legends that name different things, too tall to go inside: each goes under its own panel in the paper copy.
OWN_LEGENDS = (
    "import os\n"
    "import matplotlib.pyplot as plt\n"
    "plt.rcParams['font.sans-serif'] = ['DejaVu Sans']\n"
    "fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout='constrained')\n"
    "for ax, colour in zip(axes, ('C1', 'C5')):\n"
    "    ax.plot([], [], marker='o', mfc='none', ls='none', color=colour, label='higher, among the runs')\n"
    "    for k in range(6):\n"
    "        ax.plot([0.01, 0.05, 0.1], [0.46 + k / 1000, 0.58, 0.66], marker='o', label='Colonies in a dish, K = %d' % k)\n"
    "    ax.axhline(0.28, ls='--', color='0.3', label='Expected limit for a small dose')\n"
    "    ax.set(title='form ' + colour, xlabel='Dose level q', ylabel='Growth / (q ln(1/q)) (ratio)', xscale='log')\n"
    "    ax.legend()\n"
    "fig.suptitle('Largest growth found, against the dose')\n"
    # the boxes of the labels and the legends of the paper copy, measured on the very figure FI saves
    "import functools, json\n"
    "from matplotlib.backends.backend_agg import FigureCanvasAgg\n"
    "boxes, show = {}, FigureCanvasAgg.print_png\n"
    "@functools.wraps(show)\n"
    "def measured(self, *a, **k):\n"
    "    out = show(self, *a, **k); f = self.figure; r = self.get_renderer()\n"
    "    if f.get_size_inches()[0] < 8:\n"
    "        boxes['b'] = [[ax.xaxis.label.get_text(), ax.yaxis.label.get_text(), ax.xaxis.label.get_window_extent(r).y0,\n"
    "                       ax.get_legend().get_window_extent(r).y1] for ax in f.axes if ax.get_legend() is not None]\n"
    "    return out\n"
    "FigureCanvasAgg.print_png = measured\n"
    "os.makedirs('figures'); fig.savefig('figures/two.png')\n"
    "json.dump(boxes['b'], open('boxes.json', 'w'))\n"
)


def test_a_legend_set_under_its_panel_stays_clear_of_the_axis_label_in_the_paper_copy(tmp_path) -> None:
    """The legend's place was kept as a share of the panel's height: once the canvas was made shorter it was drawn over the
    axis label, and the label, cut at the foot of the canvas, was set on two lines, which only made it taller."""
    _layout_records(tmp_path, OWN_LEGENDS)
    boxes = json.loads((tmp_path / "boxes.json").read_text(encoding="utf-8"))
    assert len(boxes) == 2, "each legend under its own panel"
    for xlabel, ylabel, foot, top in boxes:
        assert xlabel == "Dose level q" and "\n" not in ylabel
        assert top <= foot, "the legend starts under the axis label"
