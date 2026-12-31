"""Tests for the FrontierInsight matplotlib house style (core/plot_style.py).

Covers the pure config (rcParams, facecolor-by-paper-style), the generated
bootstrap's validity (a regression guard for the json-vs-repr boolean bug),
and — the load-bearing claim — that the bootstrap actually applies the style
in a *separate* subprocess the way the execute node runs experiments.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from core.plot_style import (
    BOOT_DIRNAME,
    FI_COLOR_CYCLE,
    FI_TEAL_CMAP_NAME,
    FONT_SCALE,
    HOUSE_TICK_PT,
    fi_rcparams,
    figure_facecolor,
    write_boot,
    _boot_source,
)


# ---- facecolor tracks the paper style -----------------------------------


def test_figure_facecolor_briefing_is_warm_cream() -> None:
    assert figure_facecolor("briefing") == "#f8f7f3"


def test_figure_facecolor_latex_is_white() -> None:
    assert figure_facecolor("latex") == "white"


def test_figure_facecolor_unknown_defaults_white() -> None:
    # Anything that isn't the briefing style gets the white card.
    assert figure_facecolor("something_else") == "white"


# ---- rcParams ------------------------------------------------------------


def test_fi_rcparams_briefing_paints_all_faces_cream() -> None:
    rc = fi_rcparams("briefing")
    assert rc["figure.facecolor"] == "#f8f7f3"
    assert rc["savefig.facecolor"] == "#f8f7f3"
    assert rc["axes.facecolor"] == "#f8f7f3"


def test_fi_rcparams_latex_paints_all_faces_white() -> None:
    rc = fi_rcparams("latex")
    assert rc["figure.facecolor"] == "white"
    assert rc["axes.facecolor"] == "white"


def test_fi_rcparams_despines_and_sets_teal_heatmap() -> None:
    rc = fi_rcparams("briefing")
    assert rc["axes.spines.top"] is False
    assert rc["axes.spines.right"] is False
    assert rc["image.cmap"] == FI_TEAL_CMAP_NAME


def test_fi_rcparams_text_is_one_and_a_half_times_the_size_it_was_first_set_at() -> None:
    """The experiments draw figures 8-13 in wide and a slide shows them at 0.3-0.9
    of that, so ticks first set at 10 pt came out at 2.9-6.9 pt. The canvas and the
    dpi did not change: only these six sizes."""
    rc = fi_rcparams("latex")
    assert {key: rc[key] for key in (
        "font.size", "axes.titlesize", "axes.labelsize",
        "xtick.labelsize", "ytick.labelsize", "legend.fontsize",
    )} == {
        "font.size": 17.25, "axes.titlesize": 20.25, "axes.labelsize": 17.25,
        "xtick.labelsize": 15.0, "ytick.labelsize": 15.0, "legend.fontsize": 15.0,
    }
    assert FONT_SCALE == 1.5 and HOUSE_TICK_PT == rc["xtick.labelsize"]
    assert (rc["figure.figsize"], rc["savefig.dpi"], rc["figure.dpi"]) == ([7.0, 4.3], 200, 140)


# ---- generated bootstrap source -----------------------------------------


def test_boot_source_compiles_as_python() -> None:
    compile(_boot_source("briefing"), "<sitecustomize>", "exec")


def test_boot_source_uses_python_literals_not_json() -> None:
    """Regression: an earlier cut embedded the rc dict via json.dumps, so
    booleans rendered as JSON ``false``/``true`` and the bootstrap NameError'd
    at runtime (swallowed by its guard) — the style silently never applied.
    The rc dict must serialize with Python literals."""
    src = _boot_source("briefing")
    assert "False" in src                 # repr() of the despine flags
    assert ": false" not in src
    assert ": true" not in src
    assert ": null" not in src


def test_write_boot_creates_sitecustomize(tmp_path) -> None:
    boot_dir = write_boot(tmp_path, "briefing")
    assert boot_dir.name == BOOT_DIRNAME
    assert boot_dir == tmp_path / BOOT_DIRNAME
    assert (boot_dir / "sitecustomize.py").is_file()


# ---- in-process application ---------------------------------------------


@pytest.fixture
def _restore_rcparams():
    # matplotlib isn't in the fast-tier CI env; skip the tests that need it.
    matplotlib = pytest.importorskip("matplotlib")

    snapshot = dict(matplotlib.rcParams)
    try:
        yield
    finally:
        matplotlib.rcParams.update(snapshot)


# ---- the load-bearing test: applies in a real subprocess ----------------


def test_bootstrap_applies_in_subprocess(tmp_path) -> None:
    """Drop the bootstrap, put it on a child process's PYTHONPATH, and confirm
    a script that imports ONLY matplotlib (never core.plot_style) inherits the
    full house style — exactly how the execute node styles experiments."""
    # The probe subprocess imports matplotlib; same interpreter, so if it's
    # absent here (fast-tier CI) the child can't import it either — skip.
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "briefing")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p
        ),
    }
    probe = (
        "import json, matplotlib; rc = matplotlib.rcParams; "
        "print(json.dumps({"
        "'face': rc['axes.facecolor'], "
        "'cyc': rc['axes.prop_cycle'].by_key()['color'][0], "
        "'cmap': rc['image.cmap'], "
        "'top': rc['axes.spines.top'], "
        "'reg': 'fi_teal' in matplotlib.colormaps}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout.strip().splitlines()[-1])
    assert data["face"] == "#f8f7f3"
    assert data["cyc"] == "#0e6e6b"
    assert data["cmap"] == "fi_teal"
    assert data["top"] is False
    assert data["reg"] is True


def test_bootstrap_records_what_each_saved_figure_draws(tmp_path) -> None:
    """The validation quest's drift figure: forward Euler's 0.44 J spike on a
    linear axis, with RK4 and Velocity-Verlet flat at 0 under it."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    script = tmp_path / "plot.py"
    script.write_text(
        "import math\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "t = [i * 0.1 for i in range(2000)]\n"
        "fig, (drift, errors) = plt.subplots(1, 2)\n"
        "drift.plot(t, [0.44 * math.exp(-(x - 2) ** 2) for x in t], label='forward_euler')\n"
        "drift.plot(t, [1e-8 * math.sin(x) for x in t], label='rk4')\n"
        "drift.plot(t, [4e-5 * x / 200 for x in t], label='velocity_verlet')\n"
        "drift.axhline(0.0)\n"
        "drift.set_title('Long-term Energy Drift'); drift.set_ylabel('Energy Difference (J)')\n"
        "errors.set_yscale('log')\n"
        "errors.scatter([0.01, 0.05, 0.1], [5e-9, 3e-6, 5e-5], label='rk4')\n"
        "errors.plot([0.01, 0.05, 0.1], [float('nan'), 1e-3, 1e-1], label='euler')\n"
        "errors.set_ylim(1e-10, 1)\n"
        "plt.savefig('long_term_energy_drift.png')\n",
        encoding="utf-8",
    )
    out = subprocess.run([sys.executable, str(script)], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "long_term_energy_drift.png").is_file()
    record = json.loads((records / "long_term_energy_drift.json").read_text(encoding="utf-8"))
    assert record["file"] == "long_term_energy_drift.png"
    drift, errors = record["axes"]
    assert drift["title"] == "Long-term Energy Drift" and drift["yscale"] == "linear"
    assert {s["label"]: s["shows"] for s in drift["series"]} == {
        "forward_euler": "yes", "rk4": "flat", "velocity_verlet": "flat",
    }
    assert {s["label"]: s["shows"] for s in errors["series"]} == {"euler": "yes", "rk4": "yes"}


def test_bootstrap_records_the_smallest_tick_label_a_figure_draws(tmp_path) -> None:
    """The slide check multiplies this size by how much smaller than drawn the slide
    shows the figure, so a script's own ``tick_params(labelsize=...)`` has to count,
    not only the house style's size; a figure with no tick labels records null."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1]); fig.savefig('house.png')\n"
        "fig, (a, b) = plt.subplots(1, 2); a.plot([0, 1], [0, 1]); b.plot([0, 1], [0, 1])\n"
        "b.tick_params(labelsize=8); fig.savefig('smaller.png')\n"
        "fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1]); ax.set_xticks([]); ax.set_yticks([])\n"
        "fig.savefig('bare.png')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    ticks = {
        stem: json.loads((records / f"{stem}.json").read_text(encoding="utf-8"))["tick_pt"]
        for stem in ("house", "smaller", "bare")
    }
    assert ticks == {"house": HOUSE_TICK_PT, "smaller": 8.0, "bare": None}


def test_bootstrap_names_series_labelled_only_in_the_legend(tmp_path) -> None:
    """``ax.legend(["euler", ...])`` names the series without labelling them."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0, 1], [0, 10]); ax.plot([0, 1], [0, 0.01], '--')\n"
        "ax.scatter([0, 1], [5, 6]); ax.plot([0, 1], [3, 4], color='k', label='kept')\n"
        "ax.legend(['euler', 'rk4', 'points', 'kept'])\n"
        # Drawn like "kept" but not in the legend: it stays unnamed.
        "ax.axhline(0, color='k')\n"
        "fig.savefig('legend.png')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    (axes,) = json.loads((records / "legend.json").read_text(encoding="utf-8"))["axes"]
    assert [(s["label"], s["shows"]) for s in axes["series"]] == [
        ("euler", "yes"), ("rk4", "flat"), ("kept", "yes"), ("points", "yes"),
    ]


def test_bootstrap_joins_a_series_drawn_one_point_at_a_time(tmp_path) -> None:
    """A real quest plotted its final sizes with one scatter call per R0 and
    the label on the first call only. Recorded as that first point alone, each
    series read as "flat", and a caption that was right got flagged."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "det = {0.9: 0.0001, 1.5: 0.58, 3.0: 0.94}\n"
        "sto = {0.9: 0.11, 1.5: 0.58, 3.0: 0.94}\n"
        "for r0 in det:\n"
        # No colour, as in the quest: each call takes the next one in the cycle.
        "    ax.scatter(r0, sto[r0], label='Stochastic' if r0 == 0.9 else '')\n"
        "    ax.scatter(r0, det[r0], marker='x', color='red', label='Deterministic' if r0 == 0.9 else '')\n"
        # A marker of its own is a point, not a flat series.
        "ax.plot([2.0], [0.5], 'o', color='k', label='single')\n"
        # A line that lies flat still does, and a reference line drawn in the
        # same style is not part of it: only markers join a series.
        "ax.plot([1, 3], [0.2, 0.2], color='k', label='level')\n"
        "ax.axhline(0.94, color='k')\n"
        "ax.legend(); fig.savefig('final_size.png')\n"
        # Two labelled round-marker series and a third-colour round point:
        # which series it belongs to is unknowable, so it joins neither.
        "fig2, ax2 = plt.subplots()\n"
        "ax2.scatter([1], [0.1], color='blue', label='a'); ax2.scatter([2], [0.2], color='green', label='b')\n"
        "ax2.scatter([3], [0.9], color='orange', label='')\n"
        "ax2.legend(); fig2.savefig('ambiguous.png')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    (axes,) = json.loads((records / "final_size.json").read_text(encoding="utf-8"))["axes"]
    series = {s["label"]: s for s in axes["series"]}
    assert set(series) == {"Stochastic", "Deterministic", "single", "level"}
    assert (series["Stochastic"]["min"], series["Stochastic"]["max"]) == pytest.approx((0.11, 0.94))
    assert (series["Deterministic"]["min"], series["Deterministic"]["max"]) == pytest.approx((0.0001, 0.94))
    assert {label: s["shows"] for label, s in series.items()} == {
        "Stochastic": "yes", "Deterministic": "yes", "single": "yes", "level": "flat",
    }
    (axes,) = json.loads((records / "ambiguous.json").read_text(encoding="utf-8"))["axes"]
    assert [(s["label"], s["min"], s["max"]) for s in axes["series"]] == [("a", 0.1, 0.1), ("b", 0.2, 0.2)]


def test_bootstrap_records_the_values_of_hlines_vlines_and_bands(tmp_path) -> None:
    """A real quest drew "Large-N final-size root" with ``ax.hlines`` at 0.94 and
    the record said it lay at 0. The offsets of a segment collection or a
    fill_between band are always [0, 0]; where they are drawn is in their
    segments and their polygons."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0, 1, 2], [0.1, 0.5, 0.9], label='line')\n"
        "ax.hlines(0.94, 0, 2, linestyle=':', label='root')\n"
        "ax.hlines(0.0, 0, 2, label='zero')\n"
        "ax.vlines(1.0, 0.2, 0.6, label='marker')\n"
        "ax.fill_between([0, 1, 2], [0.3, 0.4, 0.5], [0.6, 0.7, 0.8], alpha=0.2, label='band')\n"
        "ax.scatter([1.0], [0.5], label='dot')\n"
        # In axes coordinates the numbers are fractions of the axes, not data; and a
        # mesh has no y values of its own: neither is a series of this figure.
        "ax.vlines(0.5, 0, 1, transform=ax.get_xaxis_transform(), label='across the axes')\n"
        "ax.pcolormesh([[0.0, 1.0], [0.0, 1.0]], label='mesh')\n"
        "ax.set_ylim(0, 1)\n"
        "fig.savefig('collections.png')\n"
        # A band drawn in the log axis: only its positive corners count.
        "fig2, ax2 = plt.subplots()\n"
        "ax2.set_yscale('log'); ax2.fill_between([0, 1], [1e-3, 1e-2], [1e-1, 1.0], label='band')\n"
        "ax2.hlines(1e-2, 0, 1, label='floor'); fig2.savefig('log.png')\n"
        # A band drawn in the colour of a labelled scatter is not one of its points.
        "fig3, ax3 = plt.subplots()\n"
        "ax3.scatter([0.5], [0.5], color='C0', alpha=0.2, label='pts')\n"
        "ax3.fill_between([0, 1], [0.6, 0.6], [0.9, 0.9], color='C0', alpha=0.2)\n"
        "fig3.savefig('join.png')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    (axes,) = json.loads((records / "collections.json").read_text(encoding="utf-8"))["axes"]
    series = {s["label"]: (s["min"], s["max"], s["shows"]) for s in axes["series"]}
    assert series == {
        "line": (0.1, 0.9, "yes"),
        "root": (0.94, 0.94, "flat"),
        "zero": (0.0, 0.0, "flat"),
        "marker": (0.2, 0.6, "yes"),
        "band": (0.3, 0.8, "yes"),
        "dot": (0.5, 0.5, "yes"),
    }
    (axes,) = json.loads((records / "log.json").read_text(encoding="utf-8"))["axes"]
    series = {s["label"]: (s["min"], s["max"], s["shows"]) for s in axes["series"]}
    assert series == {"band": (1e-3, 1.0, "yes"), "floor": (1e-2, 1e-2, "flat")}
    (axes,) = json.loads((records / "join.json").read_text(encoding="utf-8"))["axes"]
    assert [(s["label"], s["min"], s["max"]) for s in axes["series"]] == [("pts", 0.5, 0.5)]


def _layout_records(tmp_path, probe: str):
    """Run ``probe`` under the bootstrap, as the executor does, and return a
    function from a saved figure's stem to its layout findings."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    out = subprocess.run([sys.executable, "-c", "import matplotlib; matplotlib.use('Agg')\n" + probe],
                         env=env, cwd=tmp_path, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr

    def layout(stem: str) -> list[dict]:
        record = json.loads((records / f"{stem}.json").read_text(encoding="utf-8"))
        return record.get("layout_as_drawn", record["layout"])  # as the script drew it, before FI set a legend below

    return layout


def test_bootstrap_records_a_suptitle_drawn_over_a_panel_title(tmp_path) -> None:
    """A real quest's three-panel figure: a short, wide figure with a suptitle
    and no room made for it, so it covers the middle panel's title."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, 4))\n"
        "for ax, n in zip(axes, (100, 1000, 5000)):\n"
        "    ax.hist([0.0, 0.0, 0.6, 0.62], bins=5); ax.set_title(f'N = {n}')\n"
        "plt.suptitle('Final Size Distribution for R0 = 1.5')\n"
        "fig.savefig('titles.png')\n"
        # The same figure with the room made: nothing is drawn over anything.
        "fig2, axes2 = plt.subplots(1, 3, sharey=True, figsize=(12, 4))\n"
        "for ax, n in zip(axes2, (100, 1000, 5000)):\n"
        "    ax.hist([0.0, 0.0, 0.6, 0.62], bins=5); ax.set_title(f'N = {n}')\n"
        "fig2.suptitle('Final Size Distribution for R0 = 1.5'); fig2.subplots_adjust(top=0.76)\n"
        "fig2.savefig('room.png')\n"
    ))
    found = layout("titles")
    assert found and {f["check"] for f in found} == {"title_overlap"}
    assert "N = 1000" in {f["over"] for f in found}
    assert all(f["text"] == "Final Size Distribution for R0 = 1.5" and f["share"] >= 0.2 for f in found)
    assert layout("room") == []


def test_bootstrap_records_a_legend_drawn_over_the_lines_it_names(tmp_path) -> None:
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        # A legend placed where the lines run.
        "fig, ax = plt.subplots()\n"
        "ax.plot([0, 1], [0, 1], label='rising'); ax.plot([0, 1], [0.5, 0.5], label='level')\n"
        "ax.legend(loc='center'); fig.savefig('covered.png')\n"
        # A legend in an empty corner, with a title and no suptitle.
        "fig2, ax2 = plt.subplots()\n"
        "ax2.plot([0, 1], [0, 0.2], label='low'); ax2.set_ylim(0, 1)\n"
        "ax2.legend(loc='upper left'); ax2.set_title('Clean'); fig2.savefig('clean.png')\n"
    ))
    (found,) = layout("covered")
    assert found["check"] == "legend_over_data" and found["legend"] == ["rising", "level"]
    assert found["line_px"] > 0
    assert layout("clean") == []


def test_a_y_label_longer_than_its_panel_is_set_on_several_lines_as_the_figure_is_saved(tmp_path) -> None:
    """A figure's y label ran over its title and its legend: the panel was half as tall as the label is long. The script's
    figure keeps the label as written: its paper copy dropped all but the first line of one set on more than four. (Four
    inches: at three, the label in a wider font, as where the first fonts of the style are missing, needs five lines, more
    than the panel's width allows.)"""
    _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt, json\n"
        "label = 'Mean settling speed of the grains / the speed in still water'\n"
        "def end(name, layout, height, words):\n"
        "    fig, ax = plt.subplots(figsize=(5, height), layout=layout)\n"
        "    ax.plot([0, 1], [0, 1]); ax.set_ylabel(words); ax.set_xlabel('time'); fig.suptitle('Speed')\n"
        "    seen, draw = [], fig.canvas.print_figure\n"
        "    def printed(*args, **kwargs):\n"
        "        out = draw(*args, **kwargs); fig.canvas.draw()\n"
        "        seen.append((ax.get_ylabel(), ax.yaxis.label.get_window_extent().height / ax.get_window_extent().height))\n"
        "        return out\n"
        "    fig.canvas.print_figure = printed; fig.savefig(name + '.png')\n"
        "    assert ax.get_ylabel() == words\n"
        "    return seen[0]\n"
        "got = {'long': end('long', 'constrained', 4, label), 'short': end('short', 'constrained', 4, 'Speed'),\n"
        "       'tall': end('tall', 'constrained', 14, label)}\n"
        "json.dump(got, open('got.json', 'w'))\n"
    ))
    got = json.loads(next(tmp_path.rglob("got.json")).read_text(encoding="utf-8"))
    assert "\n" in got["long"][0] and got["long"][1] <= 1.1 and " ".join(got["long"][0].split()) == got["tall"][0]
    assert "\n" not in got["short"][0] + got["tall"][0]


def test_a_legend_larger_than_its_panel_does_not_make_the_panels_lower(tmp_path) -> None:
    """The layout engine made the panels lower for a legend set inside one of them and larger than it, and again each time the
    figure was drawn: three panels were strips a hundredth of the figure tall. The script's layout and legend stay its own."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt, json\n"
        "def heights(name, words, place):\n"
        "    fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout='constrained')\n"
        "    for ax in axes:\n"
        "        for k in range(10): ax.plot([0, 1], [k, k + 1], label=f'the sieve of number {k}')\n"
        "        ax.set_ylabel(words); ax.set_xlabel('time')\n"
        "    leg = axes[-1].legend(fontsize='x-small', **place) if place is not None else None\n"
        "    engine, seen, draw = fig.get_layout_engine(), [], fig.canvas.print_figure\n"
        "    def printed(*args, **kwargs):\n"
        "        out = draw(*args, **kwargs); seen.append([ax.get_position().height for ax in axes]); return out\n"
        "    fig.canvas.print_figure = printed; fig.savefig(name + '.png')\n"
        "    assert fig.get_layout_engine() is engine and axes[0].get_ylabel() == words and (leg is None or leg.get_in_layout())\n"
        "    return min(seen[0])\n"
        "long = 'Mean settling speed of the grains in every tank that was filled / the speed in still water'\n"
        "json.dump({'none': heights('none', 'speed', None), 'inside': heights('inside', 'speed', {}),\n"
        "           'long': heights('long', long, {}), 'beside': heights('beside', 'speed', {'bbox_to_anchor': (1, 1)})},\n"
        "          open('got.json', 'w'))\n"
    ))
    got = json.loads(next(tmp_path.rglob("got.json")).read_text(encoding="utf-8"))
    assert got["none"] > 0.5 and abs(got["inside"] - got["none"]) < 0.02 and got["long"] > 0.9 * got["none"]
    assert not [f for f in layout("inside") + layout("long") if f["check"] == "panel_too_small"]


def test_a_legend_over_the_data_is_set_below_the_panels_in_the_saved_picture_and_the_figure_is_not_changed(tmp_path) -> None:
    """In real studies legends of eight entries lay over the lines they name. Each picture is saved with them below the panels
    on a taller canvas, one legend when the panels draw each name alike; a clean picture is saved once, as it was."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt, json\n"
        "def draw(name, n, alike):\n"
        "    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')\n"
        "    for i, ax in enumerate(axes):\n"
        "        for k in range(n): ax.plot([0, 1], [k, k + 1], label=f'sieve {k if alike or not i else n - k}')\n"
        "        ax.set_ylabel('speed'); ax.legend()\n"
        "    size, engine, legs = list(fig.get_size_inches()), fig.get_layout_engine(), [ax.get_legend() for ax in axes]\n"
        "    fig.savefig(name + '.png')\n"
        "    assert list(fig.get_size_inches()) == size and fig.get_layout_engine() is engine and not fig.legends\n"
        "    assert [ax.get_legend() for ax in axes] == legs and all(leg.get_visible() for leg in legs)\n"
        "    return plt.imread(name + '.png').shape[:2]\n"
        "json.dump({'one': draw('one', 9, True), 'each': draw('each', 9, False), 'clean': draw('clean', 1, True)}, open('got.json', 'w'))\n"
    ))
    got = json.loads(next(tmp_path.rglob("got.json")).read_text(encoding="utf-8"))
    records = {n: json.loads(next(tmp_path.rglob(f"{n}.json")).read_text(encoding="utf-8")) for n in ("one", "each", "clean")}
    for name in ("one", "each"):
        assert {f["check"] for f in layout(name)} >= {"legend_over_data"} and records[name]["layout"] == []
        assert got[name][0] > 1.1 * got["clean"][0] and abs(got[name][1] - got["clean"][1]) <= 2
        assert [len(ax["series"]) for ax in records[name]["axes"]] == [9, 9]
    assert records["one"]["legend_box"] and not records["each"].get("legend_box")
    assert "layout_as_drawn" not in records["clean"]


def test_labels_and_titles_of_neighbouring_panels_do_not_run_into_each_other_in_the_saved_picture(tmp_path) -> None:
    """Three panels whose titles and x labels are each wider than their panel: a model's redraw was asked to part them, and
    failed. FI sets each on as many lines as its panel's width needs, and a legend below stays clear of the labels."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')\n"
        "label = 'Share of the coarse grains in the tank at the start of the run'\n"
        "for i, ax in enumerate(axes):\n"
        "    for k in range(8): ax.plot([0, 1], [k, k + 1], label=f'sieve {k if i else 9 - k}')\n"
        "    ax.set_title(f'Settling speed in still water, tank {i}'); ax.set_xlabel(label); ax.legend()\n"
        "fig.savefig('three.png')\n"
        "assert all(ax.get_xlabel() == label and '\\n' not in ax.get_title() for ax in axes)\n"
    ))
    assert {f["check"] for f in layout("three")} >= {"label_overlap", "legend_over_data"}
    record = json.loads((tmp_path / "records" / "three.json").read_text(encoding="utf-8"))
    assert record["layout"] == [] and "\n" not in record["axes"][0]["xlabel"] + record["axes"][0]["title"]
    for ax in record["axes"]:  # under the panel by the height of its tick labels and of two lines of the label at least
        assert ax["place"][1] - ax["legend_box"]["y1"] > 0.1


def test_a_legend_the_script_set_below_stays_clear_of_labels_set_on_more_lines(tmp_path) -> None:
    _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout='constrained')\n"
        "for i, ax in enumerate(axes):\n"
        "    ax.plot([0, 1], [i, 1], label=f'line {i}')\n"
        "    ax.set_xlabel('A long axis label with many words that overlap the next panel')\n"
        "    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.23))\n"
        "fig.savefig('below.png')\n"
    ))
    record = json.loads((tmp_path / "records" / "below.json").read_text(encoding="utf-8"))
    assert record["layout_as_drawn"] and record["layout"] == []
    boxes = [record["legend_box"]] * 2 if record.get("legend_box") else [ax["legend_box"] for ax in record["axes"]]
    for ax, box in zip(record["axes"], boxes):
        assert ax["place"][1] - box["y1"] > 0.25  # tick labels and at least three lines of the label between them


def test_legends_with_titles_of_their_own_stay_two_and_a_name_without_an_ending_is_saved_again_too(tmp_path) -> None:
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt, json, os\n"
        "fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')\n"
        "for ax, title in zip(axes, ('Washed', 'Unwashed')):\n"
        "    ax.plot([0, 1], [.5, .5], label='grains'); ax.legend(title=title, loc='center')\n"
        "open('x', 'w').write('another file'); fig.savefig('x')\n"
        "assert open('x').read() == 'another file' and os.path.exists('x.png')\n"
        "fig.savefig('y', format='png'); assert open('y', 'rb').read(4)[1:] == b'PNG' and not os.path.exists('y.png')\n"
    ))
    assert "legend_over_data" in {f["check"] for f in layout("x")}
    record = json.loads(next((tmp_path / "records").glob("x.json")).read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "records" / "y.json").read_text(encoding="utf-8"))["layout"] == []
    assert record["layout"] == [] and not record.get("legend_box") and all(ax.get("legend_box") for ax in record["axes"])


def test_a_legend_drawn_over_a_reference_line_is_measured(tmp_path) -> None:
    """A paper's figure had its legend across two dashed levels (axhline): they were no line of the data to FI."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, axes = plt.subplots(1, 3, figsize=(12.6, 4), sharey=True, layout='constrained')\n"
        "for ax in axes:\n"
        "    ax.plot([1, 2, 3], [1, 1, 1], label='measured')\n"
        "    for y in (1.2, 1.4, 1.6, 1.8): ax.axhline(y, linestyle='--', label=f'level {y}')\n"
        "axes[-1].legend(); fig.savefig('covered.png')\n"
        # a legend beside the reference line it names
        "fig2, ax2 = plt.subplots()\n"
        "ax2.axhline(0.1, label='level'); ax2.axvline(0.1); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)\n"
        "ax2.legend(loc='upper right'); fig2.savefig('clean.png')\n"
    ))
    (found,) = layout("covered")
    assert found["check"] == "legend_over_data" and found["line_px"] > 0 and "level 1.6" in found["legend"]
    assert layout("clean") == []


def test_bootstrap_records_a_legend_drawn_over_scatter_points(tmp_path) -> None:
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.scatter([0.1, 0.5, 0.9], [0.1, 0.5, 0.9], label='runs'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)\n"
        "ax.legend(loc='center'); fig.savefig('covered.png')\n"
        "fig2, ax2 = plt.subplots()\n"
        "ax2.scatter([0.1, 0.5, 0.9], [0.1, 0.5, 0.9], label='runs'); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)\n"
        "ax2.legend(loc='upper left'); fig2.savefig('clean.png')\n"
    ))
    (found,) = layout("covered")
    assert found["check"] == "legend_over_data" and found["legend"] == ["runs"] and found["points"] >= 1
    assert layout("clean") == []


def test_bootstrap_records_a_legend_drawn_over_shapes_and_not_over_a_band(tmp_path) -> None:
    """A figure drawn with shapes only (rings, wedges) had its legend across them, and nothing was recorded."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "from matplotlib.patches import Circle\n"
        "fig, ax = plt.subplots()\n"
        "ax.add_patch(Circle((0.5, 0.5), 0.05, fill=False, label='ring')); ax.set_xlim(0, 1); ax.set_ylim(0, 1)\n"
        "ax.legend(loc='center'); fig.savefig('covered.png')\n"
        "fig2, ax2 = plt.subplots()\n"
        "ax2.axvspan(0.0, 0.2, alpha=0.3, label='band'); ax2.plot([0.3, 0.9], [0.1, 0.2]); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)\n"
        "ax2.legend(loc='upper left'); fig2.savefig('clean.png')\n"
    ))
    (found,) = layout("covered")
    assert found["check"] == "legend_over_data" and found["line_px"] > 0
    assert layout("clean") == []


def test_bootstrap_records_tick_labels_that_run_into_each_other(tmp_path) -> None:
    """Long x tick labels on a small figure, each wider than its tick spacing:
    neighbours are drawn over each other. The old code measured only titles and
    legends, so this figure recorded nothing. The clean figure (short labels, a
    roomy canvas) must record nothing."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(3, 3))\n"
        "ax.plot([0, 1, 2], [0, 1, 0]); ax.set_xticks([0, 1, 2])\n"
        "ax.set_xticklabels(['settle_time_alpha_long_label', 'settle_time_beta_long_label', "
        "'settle_time_gamma_long_label'])\n"
        "fig.savefig('crowded.png')\n"
        "fig2, ax2 = plt.subplots(figsize=(8, 5))\n"
        "ax2.plot([0, 1, 2], [0, 1, 0]); ax2.set_xticks([0, 1, 2]); ax2.set_xticklabels(['a', 'b', 'c'])\n"
        "ax2.set_xlabel('gain'); ax2.set_ylabel('hit_rate'); fig2.savefig('clean.png')\n"
    ))
    found = layout("crowded")
    overlaps = [f for f in found if f["check"] == "label_overlap"]
    assert overlaps and all(f["where"] == "x-axis tick labels" and f["share"] >= 0.2 for f in overlaps)
    assert any(f["text"] == "settle_time_alpha_long_label" and f["over"] == "settle_time_beta_long_label"
               for f in overlaps)
    assert layout("clean") == []


def test_bootstrap_measures_a_legend_on_a_log_axis_where_it_is_drawn(tmp_path) -> None:
    """On a log-log axis a diagonal line is still a diagonal: the legend is
    measured in pixels, not in data units. Data that lies past the axis limits
    is clipped, so a legend beside the axes has nothing under it."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.loglog([1, 10, 100], [1, 10, 100], label='power law'); ax.legend(loc='center'); fig.savefig('covered.png')\n"
        "fig2, ax2 = plt.subplots()\n"
        "ax2.loglog([1, 10, 100], [1, 10, 100], label='power law'); ax2.legend(loc='upper left')\n"
        "fig2.savefig('clean.png')\n"
        # The line runs on past x = 5, where it is clipped; the legend sits there.
        "fig3, ax3 = plt.subplots()\n"
        "ax3.plot([0, 10], [0, 10], label='a'); ax3.set_xlim(0, 5)\n"
        "ax3.legend(loc='center left', bbox_to_anchor=(1.02, 0.5)); fig3.savefig('beside.png')\n"
    ))
    assert [f["check"] for f in layout("covered")] == ["legend_over_data"]
    assert layout("clean") == []
    assert layout("beside") == []


def test_bootstrap_records_nothing_without_a_records_folder(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    env = {k: v for k, v in os.environ.items() if k != "FI_FIGURE_RECORDS"}
    env["PYTHONPATH"] = str(boot_dir)
    probe = ("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
             "plt.plot([1, 2], label='a'); plt.savefig('a.png')")
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".json") == []


def test_a_vertical_reference_line_is_recorded_as_one_not_as_a_flat_series(tmp_path) -> None:
    """A live quest drew the deterministic final size as ``ax.axvline`` over a histogram of counts. Its y is [0, 1] in
    axes coordinates; read as data it was a series from 0 to 1, "flat" on a count axis reaching 255, and the caption
    check then had the paper call it "a flat horizontal line at a count of 1"."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.hist([0.1] * 200 + [0.6] * 50 + [0.58] * 30, bins=20, label='runs')\n"
        "ax.axvline(0.583, color='k', linestyle='--', label='Deterministic')\n"
        "ax.axhline(40, color='r', label='level')\n"
        "ax.plot([0, 1], [0.5, 0.5], transform=ax.transAxes, label='in axes coordinates')\n"
        "ax.legend(); fig.savefig('hist.png')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    (axes,) = json.loads((records / "hist.json").read_text(encoding="utf-8"))["axes"]
    series = {s["label"]: s for s in axes["series"]}
    assert series["Deterministic"] == {"label": "Deterministic", "x": pytest.approx(0.583), "shows": "vertical line"}
    # An axhline is a reference drawn flat on purpose, not a series lying flat.
    assert series["level"] == {"label": "level", "y": pytest.approx(40), "shows": "reference line"}
    assert "in axes coordinates" not in series


def test_the_engine_does_not_call_a_vertical_line_hidden_or_flat() -> None:
    from core.engine import _figure_caption_text, _figure_record_note, _hidden_series

    record = {"axes": [{"title": "N = 1000", "ylabel": "Count", "ylim": [0, 255.0], "series": [
        {"label": "Deterministic", "x": 0.583, "shows": "vertical line"}]}]}
    assert _hidden_series(record) == []
    note = _figure_record_note(record)
    assert "Deterministic a vertical line at x = 0.583" in note and "FLAT" not in note
    caption = _figure_caption_text("hist.png", record, n_seeds=None)
    assert "Marked: Deterministic at 0.583" in caption and "flat" not in caption


def test_a_reference_line_and_a_family_of_runs_are_not_called_flat(tmp_path) -> None:
    """A dashed threshold line lies flat by design; a family of runs drawn in a loop with the label on the first run is
    recorded as the family (a real figure's first run sat flat at 1.0 while the others rose and fell)."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    script = tmp_path / "plot.py"
    script.write_text(
        "import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0, 1, 2], [1.0, 1.0, 1.0], color='C0', label='R0=1.5 runs')\n"
        "ax.plot([0, 1, 2], [0.1, 0.6, 0.9], color='C0')\n"
        "ax.plot([0, 1, 2], [0.0, 0.3, 0.2], color='C0')\n"
        "ax.axhline(0.5, color='k', linestyle='--', label='threshold')\n"
        "ax.plot([0, 2], [0.8, 0.8], color='r', linestyle=':', label='known value')\n"
        "ax.plot([0, 1, 2], [0.7, 0.6, 0.5], color='g', linewidth=2.2, label='best so far')\n"
        "ax.plot([0, 1, 2], [0.95, 0.9, 0.9], color='g', linewidth=0.9, alpha=0.4)\n"
        "ax.legend()\nfig.savefig('fig.png')\n",
        encoding="utf-8",
    )
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    record = json.loads((records / "fig.json").read_text(encoding="utf-8"))
    series = {s["label"]: s for ax in record["axes"] for s in ax["series"]}
    assert (series["best so far"]["min"], series["best so far"]["max"]) == (0.5, 0.7)  # not the pale start behind it
    assert series["R0=1.5 runs"]["shows"] == "yes" and series["R0=1.5 runs"]["min"] == 0.0, series
    assert series["threshold"]["shows"] == "reference line"
    assert series["known value"]["shows"] == "reference line"


def _saved_figure_ink(tmp_path, script_body: str):
    """Run ``script_body`` under the bootstrap and return (saved width, rightmost ink column in the bottom band)."""
    from PIL import Image
    import numpy as np

    boot_dir = write_boot(tmp_path, "latex")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p)}
    out = subprocess.run(
        [sys.executable, "-c", "import matplotlib; matplotlib.use('Agg')\n" + script_body],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=180,
    )
    assert out.returncode == 0, out.stderr
    img = np.asarray(Image.open(tmp_path / "fig.png").convert("L"))
    h, w = img.shape
    cols = np.where((img[int(h * 0.88):, :] < 200).any(axis=0))[0]
    return w, int(cols.max())


_LONG_RIGHT_LABEL = (
    "import matplotlib.pyplot as plt\nimport numpy as np\n"
    "fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))\n"
    "xs = np.linspace(0, 1, 30)\n"
    "for i, ax in enumerate(axes):\n"
    "    ax.plot(xs, xs ** (i + 1)); ax.set_title('Panel %d' % (i + 1))\n"
    "axes[2].set_xlabel('Sampling noise SD relative to the reference level, per setting')\n"
    "fig.savefig('fig.png')\n"
)


def test_a_label_running_past_the_right_edge_is_kept_in_the_saved_figure(tmp_path) -> None:
    """A long x label on the right panel of a three-panel figure used to be cut at the canvas edge: matplotlib's
    tight box leaves it out. The saved image must now end after the label's last ink (no ink in the last two columns)."""
    width, last_ink = _saved_figure_ink(tmp_path, _LONG_RIGHT_LABEL)
    assert last_ink < width - 2, (width, last_ink)


def test_a_label_that_fits_is_saved_without_change_in_the_layout_check(tmp_path) -> None:
    """Known positive: a short label that fits inside the canvas keeps the figure's own layout; the widened box
    adds nothing to a figure with nothing past its edge, so a single short-labelled panel keeps its ink inside."""
    width, last_ink = _saved_figure_ink(tmp_path, (
        "import matplotlib.pyplot as plt\nimport numpy as np\n"
        "fig, ax = plt.subplots(figsize=(4, 3))\n"
        "ax.plot(np.arange(5), np.arange(5)); ax.set_xlabel('Time (s)')\n"
        "fig.savefig('fig.png')\n"
    ))
    assert last_ink < width - 2, (width, last_ink)


def test_bootstrap_records_text_written_in_a_panel_drawn_over_other_text(tmp_path) -> None:
    """Curve names written with ax.annotate at nearly one place are drawn on top of each other; names set apart are
    not. Same share, same record, same repair route as tick labels that run into each other."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([0, 1], [0, 1])\n"
        "for name in ('curve one', 'curve two'):\n"
        "    ax.annotate(name, xy=(0.5, 0.5), xytext=(4, 4), textcoords='offset points')\n"
        "fig.savefig('piled.png')\n"
        "fig2, ax2 = plt.subplots()\n"
        "ax2.plot([0, 1], [0, 1])\n"
        "ax2.annotate('curve one', xy=(0.1, 0.1)); ax2.annotate('curve two', xy=(0.6, 0.8))\n"
        "fig2.savefig('apart.png')\n"
    ))
    (found,) = layout("piled")
    assert found["check"] == "label_overlap" and found["where"] == "labels written in the panel"
    assert {found["text"], found["over"]} == {"curve one", "curve two"} and found["share"] >= 0.2
    assert layout("apart") == []


def test_bootstrap_records_error_bar_lengths_and_the_writer_is_told_how_each_series_is_drawn(tmp_path) -> None:
    """A paper called a markers-only curve "piecewise linear", named a legend entry that holds no data as an overlay, and
    wrote "mean +- SD" under bars that were all zero: the writer was told only the figure's line-style totals. FI now
    records each error bar's length and tells the writer, per series, how it is drawn (core/figure_facts.py)."""
    pytest.importorskip("matplotlib")
    from core.engine import _figure_record_note, _read_figure_records

    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([1, 2, 3, 4], [1, 2, 3, 5], linestyle='None', marker='o', label='scheme A')\n"
        "ax.plot([1, 2, 3, 4], [1, 1.5, 2.5, 4], '-', label='exact')\n"
        "ax.plot([1, 4], [2, 3], '--', label='slope guide')\n"
        "ax.plot([], [], label='limit')\n"
        "ax.errorbar([1, 2, 3], [2, 3, 4], yerr=[0, 0, 0], marker='s', label='zero bars')\n"
        "ax.errorbar([1, 2, 3], [3, 4, 5], yerr=[0.5, 1.0, 0.5], marker='^', label='real bars')\n"
        "ax.set_ylim(0, 10)\n"
        "fig.savefig('series.png')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    got = _read_figure_records(records, ["series.png"])
    note = _figure_record_note(got["series.png"])
    assert "scheme A: markers only, no line joins them (4 points)" in note
    assert "exact: a solid line, no markers (4 points)" in note
    assert "slope guide: a straight dashed line of two points, no markers" in note
    assert "limit: a legend entry with no data" in note
    assert "zero bars: a solid line with markers (3 points); error bars are all zero (none visible)" in note
    assert "real bars: a solid line with markers (3 points); error bars are drawn (largest 2, 20% of the axis span)" in note
    assert "not recorded" not in note


def test_error_bars_FI_cannot_measure_are_not_said_to_be_absent(tmp_path) -> None:
    """Bars drawn with fmt='none' (no data line), with both xerr and yerr, or by ax.bar(yerr=) were skipped by the
    measurement, and the writer was told "no error bars are drawn" under a figure that draws them."""
    pytest.importorskip("matplotlib")
    from core.engine import _figure_record_note, _read_figure_records

    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "for stem, draw in (('none', lambda ax: ax.errorbar([1, 2, 3], [2, 3, 4], yerr=[1, 1, 1], fmt='none')),\n"
        "                   ('both', lambda ax: ax.errorbar([1, 2, 3], [2, 3, 4], xerr=[.1, .1, .1], yerr=[1, 1, 1],\n"
        "                                                   marker='o', label='both')),\n"
        "                   ('bar', lambda ax: ax.bar([1, 2, 3], [2, 3, 4], yerr=[1, 1, 1])),\n"
        "                   ('plain', lambda ax: None)):\n"
        "    fig, ax = plt.subplots()\n"
        "    ax.plot([1, 2, 3], [1, 2, 3], '-', label='line')\n"
        "    draw(ax)\n"
        "    fig.savefig(stem + '.png')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    notes = {s: _figure_record_note(_read_figure_records(records, [s + ".png"])[s + ".png"])
             for s in ("none", "both", "bar", "plain")}
    for stem in ("none", "both", "bar"):
        assert "no error bars" not in notes[stem], notes[stem]
        assert "error bars are drawn (length not recorded)" in notes[stem], notes[stem]
    assert "no error bars are drawn" in notes["plain"]


def test_figure_prints_text_is_recorded_and_the_writer_is_told_a_number_no_result_holds(tmp_path) -> None:
    """A figure's own code printed "fit quality q = 0.9991" inside the plot while the paper said no such quantity was
    computed: the record kept only that a panel had text. FI now records the strings and gives them to the writer, a
    number that is none of the run's recorded results marked as such."""
    pytest.importorskip("matplotlib")
    from core.engine import _figure_record_note, _read_figure_records

    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([1, 2, 3], [1, 2, 3], label='curve A')\n"
        "ax.text(0.1, 0.8, 'fit quality q = 0.9991', transform=ax.transAxes)\n"
        "ax.text(0.1, 0.6, 'rate k = 0.5123', transform=ax.transAxes)\n"
        "ax.legend()\n"
        "fig.text(0.5, 0.01, 'note: three runs')\n"
        "fig.savefig('printed.png')\n"
        "fig2, ax2 = plt.subplots()\n"
        "ax2.plot([1, 2, 3], [1, 2, 3], label='curve A')\n"
        "fig2.savefig('plain.png')\n"
        "fig3, pair = plt.subplots(1, 2)\n"
        "[a.plot([1, 2], [1, 2]) for a in pair]\n"
        "fig3.supxlabel('Hour'); fig3.supylabel('Heat (kW)')\n"
        "fig3.savefig('shared.png')\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    got = _read_figure_records(records, ["printed.png", "plain.png", "shared.png"])
    assert (got["shared.png"]["shared_xlabel"], got["shared.png"]["shared_ylabel"]) == ("Hour", "Heat (kW)")
    assert "shared_xlabel" not in got["plain.png"]
    assert "fit quality q = 0.9991" in got["printed.png"]["axes"][0]["texts"]
    assert "curve A" in got["printed.png"]["axes"][0]["texts"]
    assert got["printed.png"]["texts"] == ["note: three runs"]
    note = _figure_record_note(got["printed.png"], results={"k": 0.5123})
    assert '"fit quality q = 0.9991" [printed in the figure, not a recorded result: 0.9991]' in note
    assert '"rate k = 0.5123"' in note and "not a recorded result: 0.5123" not in note
    assert 'the figure itself prints: "note: three runs"' in note
    # A figure with no text of its own gets the note it always did.
    assert "prints" not in _figure_record_note(got["plain.png"], results={"k": 0.5123})
    assert _figure_record_note(got["plain.png"], results={"k": 0.5123}) == _figure_record_note(got["plain.png"])


def test_bootstrap_records_text_and_legends_that_run_across_panels(tmp_path) -> None:
    """The label check used to read one axes at a time. An x label drawn over the title of the panel below it, and
    a legend anchored under its axes over the next panel, are findings; a tight-layout grid and a legend inside
    its own axes are not."""
    layout = _layout_records(tmp_path, (
        "import matplotlib.pyplot as plt\n"
        "fig, (a, b) = plt.subplots(2, 1)\n"
        "a.plot([0, 1], [0, 1]); b.plot([0, 1], [0, 1])\n"
        "a.set_xlabel('time elapsed'); b.set_title('second panel title')\n"
        "fig.subplots_adjust(hspace=0.2); fig.savefig('labels.png')\n"
        "fig2, (c, d) = plt.subplots(2, 1)\n"
        "c.plot([0, 1], [0, 1], label='alpha'); d.plot([0, 1], [0, 1])\n"
        "c.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1)); fig2.savefig('legend.png')\n"
        "fig3, axs = plt.subplots(2, 2)\n"
        "for i, x in enumerate(axs.flat):\n"
        "    x.plot([0, 1], [0, 1], label='s'); x.set_title(f'panel {i}'); x.set_xlabel('x'); x.set_ylabel('y')\n"
        "axs[0, 0].legend(loc='lower right'); fig3.tight_layout(); fig3.savefig('grid.png')\n"
    ))
    assert any(f["check"] == "label_overlap" and f["where"] == "labels of different panels"
               for f in layout("labels"))
    assert any(f["check"] == "legend_over_panel" for f in layout("legend"))
    assert layout("grid") == []


def test_a_percentage_of_a_result_and_a_setting_value_are_not_marked_unrecorded() -> None:
    """A figure printing "95%" for a recorded 0.95, or "N = 1536" for a setting of the run, was told to the writer as a
    number the run did not record. A number matches a result, the same value as a percentage, or a setting of the run."""
    from core.engine import _figure_record_note

    record = {"axes": [{"title": "", "texts": ["coverage 95.0%", "N = 1536", "q = 0.9991", "gain 12.5%"]}]}
    results = {"coverage": 0.95, "other": 3.25}
    settings = {"grid": {"n_points": [768, 1536]}}
    note = _figure_record_note(record, results=results, settings=settings)
    assert "not a recorded result: 0.9991]" in note and "not a recorded result: 12.5]" in note
    assert note.count("not a recorded result") == 2
    # Without the settings and the percentage rule (the earlier behaviour) the two true numbers were marked.
    assert "not a recorded result: 1536" in _figure_record_note(record, results=results)


def _recorded_axes(tmp_path, body: str) -> list[dict]:
    """Run a figure body under the bootstrap and return the recorded axes of the figure it saves as ``f.png``."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = ("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\nimport numpy as np\n"
             + body + "\nfig.savefig('f.png')\n")
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads((records / "f.json").read_text(encoding="utf-8"))["axes"]


def test_a_legend_key_names_every_mark_in_its_colour_whatever_the_marks_shape(tmp_path) -> None:
    """Two keys in one legend, colour for the recipe and shape for the outcome, drawn with empty plot calls: a panel whose
    marks all had the second shape was recorded as "no points" for every recipe, and a paper called the full panel
    empty; in another panel a recipe's odd mark was left out and the rest read as "flat"."""
    keys = ("    a.plot([], [], 'o', color='#0e6e6b', label='recipe A')\n    a.plot([], [], 'o', color='#c2693c', label='recipe B')\n"
            "    a.plot([], [], 's', mfc='none', color='k', label='spoiled')\n    a.plot([], [], 'o', color='#111199', label='recipe C')\n"
            "    a.set_ylim(0, 1.05)\n")
    axes = _recorded_axes(tmp_path, (
        "fig, axs = plt.subplots(1, 2)\nteal, rust = '#0e6e6b', '#c2693c'\n"
        "for x, y, c, m in [(1, .9, teal, 's'), (2, .7, teal, 's'), (1, .8, rust, 's')]:\n"
        "    axs[0].errorbar(x, y, yerr=.05, fmt=m, color=c, mfc='none')\n"
        "for x, y, c, m in [(1, 1., teal, 'o'), (2, 1., teal, 'o'), (3, .2, teal, 's'), (1, .5, rust, 'o')]:\n"
        "    axs[1].errorbar(x, y, yerr=.05, fmt=m, color=c, mfc='none' if m == 's' else c)\n"
        "for a in axs:\n" + keys))
    first, second = ({s["label"]: (s.get("min"), s.get("max"), s["shows"]) for s in a["series"]} for a in axes)
    assert first == {"recipe A": (.7, .9, "yes"), "recipe B": (.8, .8, "yes"), "spoiled": (.7, .9, "yes"),
                     "recipe C": (None, None, "no points")}
    assert second["recipe A"] == (.2, 1., "yes") and second["spoiled"] == (.2, .2, "yes")


def test_a_key_alone_with_its_shape_takes_no_mark_by_its_colour(tmp_path) -> None:
    """Colour is what a key names only when another key has the same shape: a black triangle in the legend is not every
    black circle, and two keys of two shapes name shapes, so crosses in the first key's colour are neither's."""
    marker, shapes = _recorded_axes(tmp_path, (
        "fig, (a, b) = plt.subplots(1, 2)\n"
        "a.plot([1, 2, 3], [.2, .4, .9], 'ko', label='data'); a.plot([4], [.95], 'ko'); a.plot([], [], 'k^', label='limit')\n"
        "b.plot([], [], 'o', color='#0e6e6b', label='key A'); b.plot([], [], 's', color='#c2693c', label='key B')\n"
        "b.scatter([1, 2], [.1, .2], marker='x', color='#0e6e6b'); b.set_ylim(0, 1)\n"))
    assert {s["label"]: s["shows"] for s in marker["series"]} == {"data": "yes", "limit": "no points"}
    assert {s["label"]: s["shows"] for s in shapes["series"]} == {"key A": "no points", "key B": "no points"}


def test_a_hidden_line_is_not_recorded_as_drawn(tmp_path) -> None:
    axes = _recorded_axes(tmp_path, (
        "fig, a = plt.subplots(); a.plot([1,2,3],[1,2,3],label='A'); l,=a.plot([1,2,3],[3,2,1],label='Hidden')\n"
        "l.set_visible(False)"))
    assert [s["label"] for s in axes[0]["series"]] == ["A"]


def test_a_hidden_panel_draws_nothing_and_a_colorbar_is_marked(tmp_path) -> None:
    axes = _recorded_axes(tmp_path, (
        "fig, (a, b) = plt.subplots(1, 2); a.plot([1,2],[1,2],label='A'); b.plot([1,2],[2,1],label='B')\n"
        "b.set_visible(False)"))
    assert not axes[0].get("hidden") and axes[1]["hidden"] and axes[1]["series"] == []
    axes = _recorded_axes(tmp_path, (
        "fig, a = plt.subplots(); im = a.imshow(np.random.rand(4, 4)); c = fig.colorbar(im); c.set_label('Density')"))
    assert [bool(ax.get("colorbar")) for ax in axes] == [False, True]


def test_a_line_whose_points_have_no_finite_x_holds_no_data(tmp_path) -> None:
    axes = _recorded_axes(tmp_path, (
        "fig, a = plt.subplots(); a.plot([1,2,3],[1,2,3],label='A'); a.plot([np.nan,np.nan],[1,2],label='Ghost')\n"
        "a.plot([],[],label='Empty')"))
    shows = {s["label"]: s["shows"] for s in axes[0]["series"]}
    assert shows["Ghost"] == "no points" and shows["Empty"] == "no points" and shows["A"] == "yes"


# ---- record additions: error-bar ends, text words, legend box, data limits -------------------------------------------


def _record_probe(tmp_path, body: str, stem: str = "fig"):
    """Run ``body`` (it draws on ``fig, ax`` and the probe saves it) with the recorder on; return the figure record
    (``<stem>.json``) and the per-run plot data (``<stem>.seed0.json``)."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
        "FI_FIGURE_RECORDS": str(records),
    }
    probe = ("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
             "fig, ax = plt.subplots()\n" + body + f"fig.savefig('{stem}.png')\n")
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    record = json.loads((records / f"{stem}.json").read_text(encoding="utf-8"))
    plot = json.loads((records / f"{stem}.seed0.json").read_text(encoding="utf-8"))
    return record["axes"][0], plot["axes"][0]


def test_record_holds_errorbar_extents(tmp_path) -> None:
    for panel in _record_probe(tmp_path, "ax.errorbar([1, 2], [1.0, 2.0], yerr=[0.1, 0.2], label='run A')\n"):
        (bars,) = panel["errorbars"]
        assert bars["line"] == "run A"
        assert bars["hi"] == pytest.approx([1.1, 2.2]) and bars["lo"] == pytest.approx([0.9, 1.8])


def test_record_holds_no_errorbars_for_a_figure_without_any(tmp_path) -> None:
    for panel in _record_probe(tmp_path, "ax.plot([1, 2], [1, 2], label='a')\nax.legend()\n"):
        assert panel["errorbars"] == []


def test_record_holds_text_words(tmp_path) -> None:
    _, plot = _record_probe(tmp_path, "ax.plot([1, 2], [1, 2])\nax.text(0.5, 0.5, 'r = 0.9991')\n"
                                      "ax.text(0.1, 0.1, 'x' * 300)\n")
    assert plot["texts"][0] == "r = 0.9991"
    assert plot["texts"][1] == "x" * 200
    assert plot["has_text"] is True


def test_record_holds_legend_box_inside_unit_square_for_default_legend(tmp_path) -> None:
    for panel in _record_probe(tmp_path, "ax.plot([1, 2], [1, 2], label='a')\nax.legend()\n"):
        box = panel["legend_box"]
        assert 0 <= box["x0"] < box["x1"] <= 1 and 0 <= box["y0"] < box["y1"] <= 1


def test_record_holds_no_legend_box_without_a_legend(tmp_path) -> None:
    for panel in _record_probe(tmp_path, "ax.plot([1, 2], [1, 2])\n"):
        assert panel["legend_box"] is None


def test_record_holds_data_limits(tmp_path) -> None:
    for panel in _record_probe(tmp_path, "ax.plot([1, 2], [1, 2])\nax.set_xlim(0, 5)\nax.set_ylim(-1, 3)\n"):
        assert panel["data_limits"] == {"x": [0.0, 5.0], "y": [-1.0, 3.0]}


def test_record_holds_no_errorbars_for_x_only_bars(tmp_path) -> None:
    for panel in _record_probe(tmp_path, "ax.errorbar([1, 2], [1.0, 2.0], xerr=0.3)\n"):
        assert panel["errorbars"] == []


def test_a_labelled_curve_with_bars_across_x_is_one_curve_with_its_label(tmp_path) -> None:
    """Before: its label was lost and its two caps were counted, so the caption said "3 curves with no legend label"."""
    pytest.importorskip("matplotlib")
    from core.engine import _figure_caption_text, _read_figure_records

    boot_dir, records = write_boot(tmp_path, "latex"), tmp_path / "records"
    env = {**os.environ, "FI_FIGURE_RECORDS": str(records),
           "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p)}
    probe = ("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
             "fig, ax = plt.subplots()\n"
             "ax.errorbar([1.0, 2.0, 4.0], [0, 1, 2], xerr=[[.1, .1, .1], [.2, .2, .2]], fmt='o-', capsize=3, label='edge')\n"
             "ax.set(xlabel='load', ylabel='depth'); ax.legend(); fig.savefig('edge.png')\n")
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    record = _read_figure_records(records, ["edge.png"])["edge.png"]
    assert [s["label"] for s in record["axes"][0]["series"]] == ["edge"] and "unlabelled_curves" not in record["axes"][0]
    assert _figure_caption_text("edge.png", record, n_seeds=None) == "Depth against load."


def test_an_error_bar_that_is_zero_but_for_rounding_does_not_lose_the_figure(tmp_path) -> None:
    """Before: a share of 0 with its interval gave a lower length of -3e-17 and matplotlib refused the whole figure."""
    pytest.importorskip("matplotlib")
    boot_dir, records = write_boot(tmp_path, "latex"), tmp_path / "records"
    env = {**os.environ, "FI_FIGURE_RECORDS": str(records),
           "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p)}
    probe = ("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
             "err = [[-3e-17, .1], [.2, .2]]\n"
             "fig, (a, b) = plt.subplots(1, 2)\n"
             "a.errorbar([1.0, 2.0], [0.0, .5], yerr=err, fmt='o-', label='share'); b.bar([1, 2], [0.0, .5], yerr=err)\n"
             "a.errorbar('u', 'v', yerr='e', data={'u': [1, 2], 'v': [1., 2.], 'e': [.1, .1]})\n"
             "fig.savefig('share.png')\n"
             "for wrong in ([[-.01, .1], [.2, .2]], [-3., .1]):\n"
             "    try: a.errorbar([1, 2], [0.0, .5], yerr=wrong); print('drawn')\n"
             "    except ValueError: print('refused')\n")
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and (tmp_path / "share.png").is_file(), out.stderr
    assert out.stdout.split() == ["refused", "refused"]  # a length that is really negative is still a fault


def test_a_zero_xerr_is_not_recorded_as_a_zero_width_y_bar(tmp_path) -> None:
    for panel in _record_probe(tmp_path, "ax.errorbar([1, 2], [1.0, 2.0], xerr=0)\n"):
        assert panel["errorbars"] == []


def test_record_reads_y_bars_when_x_bars_are_drawn_too(tmp_path) -> None:
    for panel in _record_probe(tmp_path, "ax.errorbar([1, 2], [1.0, 2.0], yerr=[0.1, 0.2], xerr=0.5)\n"):
        assert panel["errorbars"][0]["hi"] == pytest.approx([1.1, 2.2])


def test_a_nan_bar_keeps_the_other_bars_aligned_with_their_points(tmp_path) -> None:
    body = "ax.errorbar([1, 2, 3], [1.0, 2.0, 3.0], yerr=[0.1, float('nan'), 0.3])\n"
    for panel in _record_probe(tmp_path, body):
        bars = panel["errorbars"][0]
        assert bars["lo"][1] is None and bars["hi"][1] is None
        assert bars["hi"][0] == pytest.approx(1.1) and bars["hi"][2] == pytest.approx(3.3)


def test_record_holds_the_new_keys_for_each_panel_of_a_two_panel_figure(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p),
           "FI_FIGURE_RECORDS": str(records)}
    probe = ("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
             "fig, (a, b) = plt.subplots(1, 2)\n"
             "a.errorbar([1, 2], [1.0, 2.0], yerr=0.1, label='L'); a.legend(); a.text(0.5, 0.5, 'left note')\n"
             "b.plot([1, 2], [3, 4]); b.set_xlim(0, 9)\n"
             "fig.savefig('two.png')\n")
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    for name in ("two.json", "two.seed0.json"):
        left, right = json.loads((records / name).read_text(encoding="utf-8"))["axes"]
        assert len(left["errorbars"]) == 1 and right["errorbars"] == []
        assert left["legend_box"] is not None and right["legend_box"] is None
        assert right["data_limits"]["x"] == [0.0, 9.0]
    seed = json.loads((records / "two.seed0.json").read_text(encoding="utf-8"))["axes"]
    assert seed[0]["texts"] == ["left note"] and seed[1]["texts"] == []


def test_a_log_axis_with_hardly_a_label_gets_readable_ticks(tmp_path) -> None:
    """A symlog or log axis inside one decade labels one tick or none, so no value could be read off the figure. It gets
    plain numbers; an axis with labels enough, or with ticks the script set, is left as it is."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    probe = (
        "import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, axs = plt.subplots(1, 6, figsize=(16, 3))\n"
        "axs[0].plot([1, 2, 3], [800, 60, 20]); axs[0].set_yscale('symlog', linthresh=100)\n"
        "axs[1].plot([1, 2, 3], [21, 34, 780]); axs[1].set_yscale('log')\n"
        # matplotlib 3.11 labels some minor ticks of this range itself (then there is nothing to do); 3.10 labels none
        "axs[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())\n"
        "axs[2].plot([1, 2, 3], [1, 1e3, 1e5]); axs[2].set_yscale('log')\n"
        "axs[3].plot([1, 2, 3], [20, 30, 70]); axs[3].set_yscale('log'); axs[3].set_yticks([20, 70], labels=['low', 'high'])\n"
        "axs[4].plot([1, 2, 3], [20, 30, 70])\n"
        "axs[5].plot([1, 2, 3], [20, 30, 700]); axs[5].set_yscale('log'); axs[5].set_yticks([100])\n"
        "before = [list(ax.get_ylim()) for ax in axs]; old = [t.get_text() for t in axs[2].get_yticklabels()]\n"
        "fig.savefig('f.png')\n"
        "print(json.dumps({'ticks': [[t.get_text() for t in ax.get_yticklabels()] for ax in axs],\n"
        "                  'limits': before == [list(ax.get_ylim()) for ax in axs], 'old': old}))"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p)}
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout.strip().splitlines()[-1])
    symlog, log, decades, own, linear, placed = data["ticks"]
    assert len(placed) == 1, "ticks the script placed stay"
    assert len(symlog) >= 3 and {"100", "500"} <= set(symlog)
    assert len(log) >= 3 and "50" in log
    assert decades == data["old"]
    assert own == ["low", "high"]
    assert len(linear) >= 3
    assert data["limits"]


def test_the_labels_of_a_log_axis_do_not_run_into_each_other(tmp_path) -> None:
    """On a narrow panel matplotlib labels the ticks between the powers of ten of a log axis over each other. The axis gets
    as many labels as fit; a wide panel with the same range is left as matplotlib draws it, and labels a script's own
    formatter writes over each other are left and reported."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    records = tmp_path / "records"
    records.mkdir()
    probe = (
        "import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "from matplotlib.ticker import FuncFormatter\n"
        "def draw(name, width, own=False):\n"
        "    fig, ax = plt.subplots(figsize=(width, 2)); ax.plot([20, 40, 90], [1, 2, 3]); ax.set_xscale('log')\n"
        "    if own: ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _p: '%.4f' % v))\n"
        "    fig.savefig(name); fig.canvas.draw(); lo, hi = ax.get_xlim()\n"
        "    ticks = ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks()\n"
        "    drawn = [t.label1 for t in ticks if lo <= t.get_loc() <= hi and t.label1.get_text()]\n"
        "    boxes = sorted((t.get_window_extent().x0, t.get_window_extent().x1) for t in drawn)\n"
        "    return [len(boxes), int(sum(b[0] < a[1] for a, b in zip(boxes, boxes[1:]))), bool(getattr(ax.xaxis, '_fi_ticked', 0))]\n"
        "print(json.dumps([draw('narrow.png', 1.8), draw('wide.png', 9), draw('own.png', 1.8, True)]))"
    )
    env = {**os.environ, "FI_FIGURE_RECORDS": str(records),
           "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p)}
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr
    narrow, wide, own = json.loads(out.stdout.strip().splitlines()[-1])
    assert narrow[0] >= 2 and narrow[1:] == [0, True], narrow
    assert wide[0] >= 3 and wide[1:] == [0, False], wide
    assert own[1] > 0 and not own[2], own
    layout = {n: json.loads((records / f"{n}.json").read_text(encoding="utf-8"))["layout"] for n in ("narrow", "wide", "own")}
    assert [n for n, found in layout.items() if any(f["check"] == "label_overlap" for f in found)] == ["own"], layout


def test_marks_put_along_the_axis_are_all_recorded_and_said(tmp_path) -> None:
    """Crosses at the settings where nothing helped were drawn by one call at a fixed height of the axes. Read as one
    vertical line, only the first reached the caption, which then named 6 of the 11 crosses of a real figure."""
    from core.engine import _figure_caption_text

    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "latex")
    env = {**os.environ, "FI_FIGURE_RECORDS": str(tmp_path / "records"),
           "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p)}
    probe = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([1, 2, 3, 9], [4, 5, 3, 6], label='gain')\n"
        "t = ax.get_xaxis_transform()\n"
        "ax.plot([2, 3], [0.03, 0.03], 'x', transform=t, label='nothing helps')\n"
        "ax.plot(range(1, 9), [0.06] * 8, '+', transform=t, label='tried')\n"
        "ax.plot([4, 6], [0.9, 0.9], '-', transform=t, label='span')\n"
        "ax.legend(); fig.savefig('marks.png')\n")
    out = subprocess.run([sys.executable, "-c", probe], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    record = json.loads((tmp_path / "records" / "marks.json").read_text(encoding="utf-8"))
    said = [{k: v for k, v in s.items() if k != "shows"} for s in record["axes"][0]["series"] if s["label"] != "gain"]
    assert said == [{"label": "nothing helps", "x": 2.0, "mark": True}, {"label": "nothing helps", "x": 3.0, "mark": True},
                    {"label": "tried", "marks": 8}, {"label": "span", "x": 4.0}]
    caption = _figure_caption_text("marks.png", record, n_seeds=None)
    assert "nothing helps at 2 (" in caption and "and 3 (" in caption and "tried" not in caption


def test_bootstrap_tells_lines_apart_past_the_colours_and_leaves_a_small_figure_alone(tmp_path) -> None:
    """A script that sets no look gets, past the palette, a second channel: 24 lines are 24 looks, the first colours-many
    are solid, and a figure of up to that many lines is the very image the colour cycle alone drew. The recorder reads
    the cycle's dashes as no choice of the script: a family of runs of one hand-set colour (label on the first) is
    one series over all its runs, and a flat series is flat, not a reference line."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "briefing")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p)}
    probe = (
        "import io, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from cycler import cycler\n"
        "def draw(n):\n"
        "    fig, ax = plt.subplots()\n"
        "    for k in range(n):\n"
        "        ax.plot([0, 1, 2], [k, k + 1, k], label=str(k))\n"
        "    buf = io.BytesIO(); fig.savefig(buf, format='png'); plt.close(fig)\n"
        "    return [(l.get_color(), str(l._unscaled_dash_pattern), l.get_marker()) for l in ax.lines], buf.getvalue()\n"
        "looks, _ = draw(24)\n"
        "colours = matplotlib.rcParams['axes.prop_cycle'].by_key()['color'][:8]\n"
        "few, image = draw(8)\n"
        "matplotlib.rcParams['axes.prop_cycle'] = cycler(color=colours)\n"
        "_, plain = draw(8)\n"
        "print(json.dumps({'distinct': len(set(looks)), 'solid': [l[1] for l in looks[:8]], 'same_image': image == plain}))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout.strip().splitlines()[-1])
    assert data["distinct"] == 24
    assert data["solid"] == ["(0, None)"] * 8
    assert data["same_image"] is True


def test_a_line_whose_colour_the_script_chose_takes_no_dash_of_the_cycle(tmp_path) -> None:
    """Ten runs drawn in one colour: the ninth and tenth came out dashed, and nothing said what a dash meant."""
    pytest.importorskip("matplotlib")
    boot_dir = write_boot(tmp_path, "briefing")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(boot_dir), os.environ.get("PYTHONPATH", "")) if p)}
    probe = (
        "import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "for k in range(10):\n    ax.step([0, 1], [k, k], color='C0')\n"
        "ax.plot([0, 1], [0, 1], 'k')\nax.plot([0, 1], [0, 1], color='black', ls='--')\n"
        "own = [str(l._unscaled_dash_pattern) for l in ax.lines]\n"
        "auto = [ax.plot([0, 1], [0, 1])[0] for k in range(9)]\n"
        "colours = matplotlib.rcParams['axes.prop_cycle'].by_key()['color'][:9]\n"
        "ax.set_prop_cycle(color=['red', 'blue'], linestyle=['--', ':'])\n"
        "set_by_it = [str(ax.plot([0, 1], [0, 1], color='black')[0]._unscaled_dash_pattern) for k in range(2)]\n"
        "print(json.dumps({'own': own, 'set_by_it': set_by_it, 'colours': [l.get_color() for l in auto] == colours, "
        "'auto': [l._unscaled_dash_pattern[1] is None for l in auto]}))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout.strip().splitlines()[-1])
    assert data["own"][:11] == ["(0, None)"] * 11 and "None" not in data["own"][11]
    assert data["colours"] and data["auto"] == [True] * 8 + [False], "the lines after them begin the cycle, as with colours alone"
    assert "None" not in "".join(data["set_by_it"]) and len(set(data["set_by_it"])) == 2, "a cycle the script set keeps its styles"


def test_a_dash_the_cycle_gave_is_no_choice_of_the_script_to_the_recorder(tmp_path) -> None:
    """12 runs of one hand-set colour, the label on the first only, are one series over all 12 runs; and a flat series drawn
    9th (dashed by the cycle) is a flat series, not a reference line."""
    axes = _recorded_axes(tmp_path, (
        "fig, a = plt.subplots()\nx = np.linspace(0, 1, 20)\n"
        "for i in range(12):\n    a.plot(x, 1 + i * x, color='#1f77b4', label='runs' if i == 0 else None)\n"))
    assert {k: v for k, v in axes[0]["series"][0].items() if k in ("label", "min", "max")} == {"label": "runs", "min": 1.0, "max": 12.0}
    axes = _recorded_axes(tmp_path, (
        "fig, a = plt.subplots()\nx = np.linspace(0, 1, 20)\n"
        "for i in range(10):\n    a.plot(x, np.full_like(x, 0.5) if i >= 8 else x * (i + 1), label='s%d' % i)\n"))
    assert [s["shows"] for s in axes[0]["series"][8:]] == ["flat", "flat"]
