"""The figures a study is asked for whose values its own code wrote to its files (core/file_figures.py): the model names the
file and its columns; FI checks the choice against the file and draws the points."""
import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from core import file_figures as F
from core import file_tables as T
from core.engine import Engine
from core.engine_base import _figure_caption_text

PROTOCOL = {"grid": {"speed": [1, 2, 3, 4, 5], "mixer": ["paddle", "anchor"], "heat_c": [20, 40]},
            "labels": {"heat_c": "Temperature (°C)"},
            "metrics": [{"id": "yield_pct", "label": "Yield (%)", "unit": "one run"}, {"id": "loss", "label": "Loss", "unit": "one run"}]}


def _rows(**over):
    return [{"mixer": m, "speed": s, "heat_c": h, "yield_pct": 10 * s + h, "loss": "" if (m, s) == ("anchor", 3) else 0.1 * s,
             "power_w": 10.0 ** s, **over} for m in ("paddle", "anchor") for s in range(1, 6) for h in (20, 40)]


def _found(rows=None):
    return [T._sheet("sweep.csv", rows if rows is not None else _rows())]


def _choice(**over):
    return {"answers": "yield and loss against speed", "sheet": "sweep.csv", "where": {"heat_c": ["20"]},
            "along": {"column": "speed", "name": "Speed", "unit": "rpm"}, "lines": {"column": "mixer", "name": "Mixer", "words": {}},
            "results": [{"column": "yield_pct", "name": "anything"}, {"column": "loss", "name": "Loss"},
                        {"column": "power_w", "name": "Power", "unit": "W"}], **over}


def test_the_points_are_the_file_s_and_a_missing_one_is_a_gap_that_is_counted():
    spec, why = F.build(_choice(), _found(), PROTOCOL, "")
    assert why == ""
    assert spec["xlabel"] == "Speed"
    assert [p["ylabel"] for p in spec["panels"]] == ["Yield (%)", "Loss", "Power (W)"]
    assert spec["panels"][0]["lines"] == {m: [[1, 2, 3, 4, 5], [30, 40, 50, 60, 70]] for m in ("paddle", "anchor")}
    assert spec["panels"][1]["lines"]["anchor"][1][2] is None and [p["log"] for p in spec["panels"]] == [False, False, True]
    assert "Only the rows with Temperature (°C) = 20." in spec["note"] and "no number for 1 of the 30 points" in spec["note"]


@pytest.mark.parametrize("over, said", [
    ({"where": {}}, "several values of heat_c"),
    ({"where": {"heat_c": ["30"]}}, "never takes 30"),
    ({"sheet": "other.csv"}, "there is no sheet"),
    ({"along": {"column": "mixer", "name": "Mixer"}, "lines": {}}, "no column of numbers"),
    ({"lines": {}}, "several values of mixer"),
    ({"results": []}, "`results` must name"),
    ({"results": [{"column": "speed", "name": "Speed"}]}, "`results` must name"),
    ({"results": [{"column": "yeild", "name": "Yield"}]}, "no column 'yeild'"),
    ({"results": [{"column": "power_w", "name": "power_w"}]}, "must say in words"),
    ({"results": [{"column": "power_w", "name": "Power at 17"}]}, "types a number (17)"),
    ({"lines": {"column": "mixer", "words": {"paddle": "x", "anchor": "x"}}}, "a name of its own"),
])
def test_a_choice_the_file_does_not_bear_out_is_refused(over, said):
    spec, why = F.build(_choice(**over), _found(), PROTOCOL, "")
    assert spec == {} and said in why


def test_rows_of_a_check_run_beside_the_main_ones_are_refused_and_so_is_a_short_axis():
    found = _found(_rows(mesh=1.0) + _rows(mesh=0.5))
    assert "two rows stand at the same speed and mixer" in F.build(_choice(), found, PROTOCOL, "")[1]
    assert F.build(_choice(where={"heat_c": ["20"], "mesh": ["1.0"]}), found, PROTOCOL, "")[1] == ""
    assert "make a table" in F.build(_choice(), _found([r for r in _rows() if r["speed"] < 4]), PROTOCOL, "")[1]


def test_lines_measured_at_other_places_are_whole_and_a_cut_axis_and_a_second_copy_are_said():
    rows = [r for r in _rows() if not (r["mixer"] == "paddle" and r["speed"] == 2)] + [dict(_rows()[0], speed=9)]
    spec, why = F.build(_choice(where={"heat_c": ["20"], "speed": ["1", "2", "3", "4", "5"]}), _found(rows), PROTOCOL, "")
    assert why == "" and spec["panels"][0]["lines"]["paddle"] == [[1, 3, 4, 5], [30, 50, 60, 70]]
    assert "The file also holds other values of Speed." in spec["note"]
    made, wrong = F.made({"figures": [_choice(), _choice()]}, _found(), PROTOCOL, "")
    assert len(made) == 1 and "the same as another one" in wrong[0]


def test_more_lines_than_a_panel_takes_become_two_figures_and_the_ending_of_a_file_may_be_left_out():
    """A real study's eleven lines were refused, and the figure was gone though the answer only had to be split."""
    found = _found([dict(r, mixer=f"{r['mixer']} {k}") for r in _rows() for k in "abcde"])
    assert "make two figures" in F.build(_choice(sheet="sweep"), found, PROTOCOL, "")[1]
    half = _choice(where={"heat_c": ["20"], "mixer": [f"paddle {k}" for k in "abcde"]})
    spec, why = F.build(half, found, PROTOCOL, "")
    assert why == "" and len(spec["panels"][0]["lines"]) == 5
    assert "The file also holds other lines." in spec["note"] and "paddle" not in spec["note"]


def test_one_figure_that_fails_leaves_the_other(tmp_path):
    good, _ = F.build(_choice(), _found(), PROTOCOL, "")
    names, why = asyncio.run(F.draw(tmp_path, tmp_path / ".fi", [{**good, "panels": []}, good], "briefing"))
    assert names == ["from_the_files_2.png"] and "from_the_files_1.png" in why


def test_lines_told_apart_by_a_number_say_what_the_number_is():
    spec, why = F.build(_choice(where={"mixer": ["paddle"]}, lines={"column": "heat_c", "name": "Heat", "unit": "C"}), _found(), PROTOCOL, "")
    assert why == "" and list(spec["panels"][0]["lines"]) == ["Heat (C): 20", "Heat (C): 40"]


def _engine(tmp_path):
    (tmp_path / ".fi").mkdir(exist_ok=True)
    return SimpleNamespace(quest_root=tmp_path, fi_dir=tmp_path / ".fi", _log=logging.getLogger("t"),
                           config=SimpleNamespace(output=SimpleNamespace(paper_style="briefing")))


def test_a_kept_figure_is_drawn_recorded_and_captioned_beside_the_study_s_own(tmp_path):
    me = _engine(tmp_path)
    spec, _ = F.build(_choice(), _found(), PROTOCOL, "")
    T.keep(tmp_path, "of", [], [], [], [spec])
    out = asyncio.run(Engine._file_figures(me, {"figures": ["own.png"], "figure_records": {"own.png": {"axes": []}}}))
    assert out["figures"] == ["own.png", "from_the_files_1.png"] and set(out["figure_records"]) == set(out["figures"])
    assert (tmp_path / "figures/from_the_files_1.png").is_file() and (tmp_path / "figures/paper/from_the_files_1.pdf").is_file()
    caption = _figure_caption_text("from_the_files_1.png", out["figure_records"]["from_the_files_1.png"], n_seeds=None)
    assert "Yield (%) against Speed" in caption and "Power (W) against Speed" in caption and "Temperature (°C) = 20" in caption
    assert T.not_made(tmp_path) == []
    # The files changed: the same name now shows other values, and the state says so.
    T.keep(tmp_path, "of2", [], [], [], [F.build(_choice(where={"heat_c": ["40"]}), _found(), PROTOCOL, "")[0]])
    again = asyncio.run(Engine._file_figures(me, out))
    assert "= 40" in again["figure_records"]["from_the_files_1.png"]["note"]
    # When the study no longer asks for one, it leaves the paper's figures.
    T.keep(tmp_path, "of", [], [], [], [])
    assert asyncio.run(Engine._file_figures(me, out))["figures"] == ["own.png"]
    assert asyncio.run(Engine._file_figures(me, {"figures": ["own.png"], "figure_records": {"own.png": {}}})) == {}


def test_a_figure_that_cannot_be_drawn_is_said_and_the_paper_goes_on(tmp_path, monkeypatch):
    async def fails(*_a, **_k):
        raise OSError("no room")

    monkeypatch.setattr(F, "draw", fails)
    spec, _ = F.build(_choice(), _found(), PROTOCOL, "")
    T.keep(tmp_path, "of", ["t"], ["x"], ["b"], [spec])
    assert asyncio.run(Engine._file_figures(_engine(tmp_path), {"figures": ["own.png"], "figure_records": {}})) == {}
    kept = json.loads((tmp_path / T.RECORD).read_text(encoding="utf-8"))
    assert kept["tables"] == ["t"] and kept["body"] == ["b"] and "Yield (%); Loss; Power (W) (FI could not draw it)" in kept["not_made"][1]


def _searched(root):
    rows = [{"event": "evaluation", "n": n, "stage": "local", "start": 0, "objective": y, "feasible": True, "status": "ok", "level": {"mixer": m}}
            for n, (m, y) in enumerate([("paddle", 1.0), ("paddle", 2.0), ("rotor", 5.0), ("rotor", 6.0)], 1)]
    for d in ("raw", "results", "figures"):
        (root / d).mkdir()
    (root / "raw/optimisation_ledger.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (root / "results/best_design.json").write_text(json.dumps({
        "objective": {"quantity": "yield_pct", "direction": "maximise"}, "best": {"design": {}, "objective": 6.0},
        "compared": {"levels": [{"level": {"mixer": "paddle"}, "best": {"objective": 2.0}},
                                {"level": {"mixer": "rotor"}, "best": {"objective": 6.0}}]}}), encoding="utf-8")


def test_the_search_is_drawn_by_fi_beside_an_analysis_the_study_s_code_wrote(tmp_path):
    _searched(tmp_path)
    (tmp_path / "figures/search_progress.png").write_bytes(b"drawn by the study's code, all alternatives in one line")
    me = _engine(tmp_path)
    me._protocol_block = lambda _state: PROTOCOL
    asyncio.run(Engine._draw_the_search(me, {}))
    assert (tmp_path / "figures/search_progress.png").stat().st_size > 1000 and (tmp_path / "figures/paper/search_progress.pdf").is_file()
    record = json.loads((tmp_path / ".fi/figure_records/search_progress.json").read_text(encoding="utf-8"))
    assert [s["label"] for s in record["axes"][0]["series"]] == ["mixer = paddle", "mixer = rotor"]
    caption = _figure_caption_text("search_progress.png", record, n_seeds=None)
    assert "best so far" in caption and "Each alternative was searched on its own" in caption
    (tmp_path / "raw/optimisation_ledger.jsonl").unlink()  # nothing to draw is no reason to stop
    asyncio.run(Engine._draw_the_search(me, {}))
    left = [p for p in tmp_path.rglob("search_progress.*")]
    assert not left  # nor is an older figure of that name left to pass for FI's
