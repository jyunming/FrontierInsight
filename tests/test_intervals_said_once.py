"""The delivered paper says an interval's kind and the trials behind it once in a section, not beside every number
(core/paper_values.py ``intervals_said_once``); the engine's own copy, which FI's checks read, keeps the full words."""

from __future__ import annotations

from core import paper_facts as pf
from core import paper_values as pv


def _v(text: str, key: str = "y:mean_ci @ a=1") -> str:
    return pv._OPEN.format(key=key) + text + pv.CLOSE


A = "0.66 (95% Wilson CI 0.61 to 0.71; 300 trials)"
B = "0.64 (95% Wilson CI 0.58 to 0.69; 300 trials)"


def test_the_kind_and_the_trials_are_said_where_they_change_and_again_in_the_next_section() -> None:
    paper = (f"## Results\n\n### First\n\nIt is {_v(A)}, then {_v(B)} and {_v('0.94 (95% Wilson CI 0.91 to 0.96; 200 trials)')}. "
             f"Its mean is {_v('5.1 (95% CI 4.9 to 5.3; 200 trials)')}, over all "
             f"{_v('5.0 (mean over 3 settings; 95% CI 4.8 to 5.2; 600 trials)')}.\n\n### Second\n\nHere {_v(B)}.\n")
    assert pf.for_reader(paper) == (
        "## Results\n\n### First\n\nIt is 0.66 (95% Wilson CI 0.61 to 0.71; 300 trials), then 0.64 (0.58 to 0.69) and "
        "0.94 (0.91 to 0.96; 200 trials). Its mean is 5.1 (95% CI 4.9 to 5.3), over all "
        "5.0 (mean over 3 settings; 4.8 to 5.2; 600 trials).\n\n### Second\n\nHere 0.64 (95% Wilson CI 0.58 to 0.69; 300 trials).\n")
    assert pf.without_marks(paper).count("95%") == 6, "the copy FI's checks, the slides and the poster read is as it was"


def test_a_table_and_a_caption_keep_their_words_and_so_does_what_the_writer_typed() -> None:
    typed = "The source gives 0.5 (95% CI 0.4 to 0.6; 300 trials)."
    paper = (f"## Results\n\nIt is {_v(A)}. {typed}\n\n| a | y |\n|---|---|\n| 1 | {_v(A)} |\n| 2 | {_v(B)} |\n\n"
             f"![**Figure 1.** At a = 2 it is {_v(B)}.](figures/f.png)\n\n**Figure 2.** The second,\nat a = 2, is {_v(B)}.\n")
    assert pf.for_reader(paper) == pf.without_marks(paper)


def test_after_an_interval_of_another_kind_of_words_the_kind_is_said_again() -> None:
    between = _v("0.90 (0.85 to 0.95 with its numerical error; the same in all 300 trials)")
    paper = f"## Results\n\n{_v(A)}, {between}, {_v(B)}.\n"
    assert pf.for_reader(paper) == pf.without_marks(paper)
    assert pf.for_reader("") == "" and pf.for_reader("# T\n\nNo value.\n") == "# T\n\nNo value.\n"


def test_after_an_interval_the_writer_typed_the_kind_is_said_again() -> None:
    for typed in ("The source has 0.5 (90% CI 0.4 to 0.6).", "The source ran 10 000 simulations."):
        paper = f"## Results\n\nIt is {_v(A)}. {typed} At a = 2 it is {_v(B)}, then {_v(A)}.\n"
        assert pf.for_reader(paper) == pf.without_marks(paper).replace("then " + A, "then 0.66 (0.61 to 0.71)")


def test_the_words_are_the_ones_the_formatter_writes() -> None:
    # A change of the wording of ``fmt`` that this pass does not follow would bring the full words back beside every number.
    for method, name in (("95% Wilson interval", "95% Wilson CI"), ("95% t interval", "95% CI"), ("95% chi-square interval", "95% chi-square CI")):
        for settings in (0, 3):
            text = pv.fmt(pv.Measured(0.5, "interval", 0.4, 0.6, method, 300, settings=settings), "mean_ci")
            found = pv._INTERVAL_WORDS.search(text)
            assert found and found["kind"] == name and found["trials"] == "; 300 trials", text


def test_a_unit_still_stands_beside_its_number() -> None:
    paper = f"## Results\n\n{_v(A)} and {_v('70 (95% CI 68 to 72; 300 trials)', 'width_nm:mean_ci @ a=1')} nm, {_v('71 (95% CI 69 to 73; 300 trials)', 'width_nm:mean_ci @ a=2')} nm.\n"
    assert "70 nm (95% CI 68 to 72), 71 nm (69 to 73)." in pf.for_reader(paper)
