"""What a study's program says in words about its results reaches the analysis, the writer and the check of the claims.

Cause this guards against: a program printed, at the end of a results text of half a million characters, that a run was
started from a prepared state where the plan's start did not exist. The text was cut before that sentence and the writer
is never given it, so the paper described the plan's method.
"""
from __future__ import annotations

from core import program_notes
from core.engine_base import _compact_result_json_block

SAID = "Where the warm-up ends cold, the cooling run starts from a heated block, not from the warm-up's end."
MEAN = "crack_count is a mean over the first ten loaves of a setting, not over all of them."


def _result(settings: int = 1) -> dict:
    return {"oven": "steam", "rise": 1.2, "headline": "short label",
            "by_setting": {f"load={i}": {f"m{k}": 0.123456 * k for k in range(40)} for i in range(settings)},
            "why_missing": {"spread": "only one loaf was baked at this setting, so it has no spread"},
            "notes": [SAID, MEAN]}


def test_the_sentences_are_found_wherever_they_are_and_labels_are_not() -> None:
    lines, left_out = program_notes.collect(_result())
    assert lines == [SAID, MEAN, "why_missing / spread: only one loaf was baked at this setting, so it has no spread"]
    assert left_out == 0


def test_a_result_with_no_words_adds_nothing() -> None:
    for result in (None, {}, {"rise": 1.0, "best": "steam"}, [1, 2]):
        assert program_notes.for_analysis(result) == program_notes.for_writer(result) == program_notes.for_checker(result) == ""


def test_a_sentence_said_of_many_settings_is_given_once_and_the_length_is_bounded_and_said() -> None:
    many = {f"load={i}": {"note": f"At load {i} the crust was measured on {i + 3} loaves of the batch only."} for i in range(50)}
    assert len(program_notes.collect(many)[0]) == 1
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    long = {"notes": [f"The {w} oven was left out of the comparison for want of steam. " * 5 for w in words]}
    lines, left_out = program_notes.collect(long, max_chars=700)
    assert len(lines) == 2 and left_out == 4


def test_what_fi_itself_put_into_the_result_is_not_the_programs_word() -> None:
    assert program_notes.collect({"fi_search": {"check": {"says": "the best design was measured again at finer settings"}}}) == ([], 0)


def test_the_cut_results_text_has_lost_the_sentences_and_the_blocks_have_them() -> None:
    big = _result(settings=400)
    cut, whole = _compact_result_json_block({"result_json_seed_0": big})
    assert whole > len(cut) and SAID not in cut  # why the block is needed
    for block in (program_notes.for_analysis(big), program_notes.for_writer(big), program_notes.for_checker(big)):
        assert SAID in block and MEAN in block
