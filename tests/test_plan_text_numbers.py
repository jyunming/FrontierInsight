"""A number the plan states in its own words is the plan's: a true sentence about the method is not sent back for it. A number
the plan no longer has (FI made the study smaller) and a typed result still are."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import yaml

from core import paper_facts, typed_numbers

PROTOCOL = {"grid": {"depth": [1, 2]}, "runs_per_setting": 40, "constants": {"width": 2.5}}
TEXT = "The vessel is split into 36 cells, 34 of them full; the search range is [-0.75, 0.75] and 1,200 steps are taken."


def _quest(root: Path, *, runs_before: int = 300, method: str = TEXT) -> Path:
    def page(runs: int) -> str:
        block = {"hypothesis": "h", "method": method + f" Each setting has {runs_before} runs.",
                 "protocol": {**PROTOCOL, "runs_per_setting": runs}}
        return "# Plan\n\n## The design\n\n```yaml\n" + yaml.safe_dump(block, sort_keys=False) + "```\n"

    (root / ".fi" / "plan_versions").mkdir(parents=True)
    (root / ".fi" / "plan_versions" / "plan.v1.md").write_text(page(runs_before), encoding="utf-8")
    (root / "plan.md").write_text(page(PROTOCOL["runs_per_setting"]), encoding="utf-8")
    return root


def _flagged(root: Path, sentence: str) -> list[str]:
    return [token for token, _s in paper_facts.untraced_typed(sentence + "\n", PROTOCOL, "", root)]


def test_a_number_the_plan_states_in_its_text_is_the_plan_s(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    assert _flagged(root, "The vessel has 36 cells, of which 34 are full.") == []
    assert _flagged(root, "The search range was -0.75 to 0.75, in 1,200 steps.") == []
    assert paper_facts.typed_hits("The vessel has 36 cells.\n", PROTOCOL, "", root) == []


def test_known_positive_a_result_and_a_number_of_no_plan_are_still_reported(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    assert _flagged(root, "The mean depth was 0.417.") == ["0.417"]
    assert _flagged(root, "The vessel has 35 cells.") == ["35"]


def test_a_size_the_plan_no_longer_has_does_not_pass_from_its_old_text(tmp_path: Path) -> None:
    """The plan had 300 runs per setting and its text still says so; FI made it 40."""
    root = _quest(tmp_path)
    assert _flagged(root, "Each setting has 300 runs.") == ["300"]


def test_the_level_of_fi_s_intervals_is_not_taken_from_the_text(tmp_path: Path) -> None:
    root = _quest(tmp_path, method="Every mean is given with a 95% interval.")
    assert _flagged(root, "Every mean has a 95% interval.") == ["95%"]


def test_without_a_plan_that_can_be_read_nothing_is_added(tmp_path: Path) -> None:
    assert paper_facts.plan_text_numbers(None) == frozenset()
    assert paper_facts.plan_text_numbers(tmp_path) == frozenset()
    (tmp_path / "plan.md").write_text("no design block with 36 cells", encoding="utf-8")
    assert paper_facts.plan_text_numbers(tmp_path) == frozenset()


def test_the_sign_and_the_thousands_of_a_number_in_a_text() -> None:
    assert typed_numbers.numbers_in_text("from -2 to 5{,}000, or 3-5") == {Decimal(-2), Decimal(5000), Decimal(3), Decimal(5)}


def test_a_value_the_plan_foresees_does_not_pass_as_one_measured(tmp_path: Path) -> None:
    root = _quest(tmp_path)
    plan = (root / "plan.md").read_text(encoding="utf-8")
    foreseen = "hypothesis: The depth is 0.93 at most.\nexpected_outcome: A depth near 0.88.\n"
    (root / "plan.md").write_text(plan.replace("hypothesis: h\n", foreseen), encoding="utf-8")
    assert _flagged(root, "The mean depth was 0.93.") == ["0.93"]
    assert _flagged(root, "The mean depth was 0.88.") == ["0.88"]
    assert _flagged(root, "The vessel has 36 cells.") == []  # the method's own numbers still pass


def test_a_list_in_brackets_a_typeset_minus_and_a_date() -> None:
    assert typed_numbers.numbers_in_text("[1,500] and [0,100]") == {Decimal(1), Decimal(500), Decimal(0), Decimal(100)}
    assert typed_numbers.numbers_in_text("(\N{MINUS SIGN}0.5) and 3 -5") == {Decimal("-0.5"), Decimal(3), Decimal(5)}
    assert typed_numbers.numbers_in_text("on 2026-12-23, 1,234,567 runs") == {Decimal(1234567)}
