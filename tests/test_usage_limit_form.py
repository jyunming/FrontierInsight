"""A usage limit is known by the form of its sentence, whatever the limit is named for (core/provider.py
``used_up_limit``), and a finding whose request no model answered is asked about again.

Real failure: the Claude CLI said "You've hit your 5-hour limit ...". No phrase FI listed held it, so each refusal was tried
four times as a passing failure, no finding of the second reader was tested, and the record said the reading was final."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from core import code_review as cr
from core import provider
from core.engine import ModelUnavailable
from core.provider import _check_output_gates, _CliTransientError, _retry_cli_error, limit_resumes_at, used_up_limit
from tests.test_code_review import WITH_PLAN, _engine
from tests.test_code_review_repair import HEADLINE_FINDING, _Script, attempt

pytestmark = pytest.mark.usefixtures("this_python")

CLAUDE = "claude.EXE exited rc=1 (stream error: You've hit your 5-hour limit \u00b7 resets 11pm (Europe/Brussels) \u00b7 out of usage credits): "


@pytest.mark.parametrize("text", [
    CLAUDE,
    "You've hit your weekly limit \u00b7 resets Dec 18, 9pm (Europe/Brussels)",
    "You have hit your session limit \u00b7 resets 5pm",
    "You've hit your limit \u00b7 resets 3am",
    "You've reached your Opus limit for this week.",
    "You've hit your org's monthly usage limit",
    "You've hit your monthly spend limit",
    "You have reached your specified API usage limits. You will regain access on 2026-02-01.",
    "You have reached your daily request limit.",
    "You\u2019ve hit your usage limit for gpt-x. Switch to another model now",
    "You\u2019ve hit your usage limit. Upgrade to Pro or try again at Nov 4th, 2026 10:49 AM.",
    "You've reached your workspace credit limit",
    "You hit your spend cap set in your workspace. Increase your spend cap to continue.",
    "You have exhausted your daily quota on this model.",
    "5-hour limit reached \u2219 resets 3pm",
    "Usage limit reached for gemini-x-pro.",
    "Session limit reached",
    "5-hour limit reached",
    "You're out of extra usage \u00b7 resets 3pm",
    "You're out of usage credits. Run /usage-credits to keep going",
    "Your workspace is out of credits. Add credits to continue.",
    "Your weekly limit has been reached. It resets Jan 5 at 9am.",
    "Usage limit has been reached. Try again at 7:10 PM.",
    "Your weekly limit has been reached. The request timed out in 30 seconds.",
    "This account has hit its weekly limit",
    "You've used all of your 5-hour limit \u00b7 resets 11pm",
    "You've reached the 5-hour limit for your plan. Resets at 11pm.",
    "5-hour usage limit exceeded, resets in 2h 11m",
    "You have exceeded your monthly usage limit.",
    "You've exceeded your premium request allowance. Upgrade to continue.",
    "You have exhausted your capacity on this model. Your quota will reset after 21h4m.",
    "You\u2019ve hit your 5\u2011hour limit \u00b7 resets in 12m",
])
def test_a_used_up_limit_is_known_by_its_form_and_not_retried(text: str) -> None:
    assert used_up_limit(text)
    assert _retry_cli_error(_CliTransientError(text)) is False


@pytest.mark.parametrize("text", [
    "rate limit exceeded \u00b7 resets in 30s",
    "fatal: API rate limit exceeded",
    "You've hit your rate limit. Please wait a minute.",
    "Sorry, you've hit a rate limit that restricts the number of model requests you can make.",
    "You've reached your limit of 5 requests per minute.",
    "API Error: Server is temporarily limiting requests (not your usage limit)",
    "API Error: 529 overloaded_error",
    "Selected model is at capacity. Please try a different model.",
    "exceeded retry limit, last status: 429 Too Many Requests",
    "Context limit reached \u00b7 /compact to continue",
    "You've reached your context window limit",
    "You've hit your output token limit",
    "You have reached your time limit.",
    "Agent depth limit reached. Solve the task yourself.",
    "Responses websocket connection limit reached (60 minutes). Create a new websocket connection to continue.",
    "Approaching weekly limit \u00b7 resets Mon 9am",
    "You've used 90% of your session limit \u00b7 resets 5pm",
    "You've hit your request limit \u00b7 resets in 30 seconds",
    "You have exhausted your capacity on this model. Your quota will reset after 3s.",
    "You exceeded your current quota, please check your plan. Please retry in 41.5s.",
    "You have reached your turn limit",
])
def test_a_passing_limit_and_a_limit_of_one_request_are_still_tried_again(text: str) -> None:
    assert not used_up_limit(text)
    assert _retry_cli_error(_CliTransientError(text)) is True


@pytest.mark.parametrize("text", [
    "You've hit your 5-hour limit \u00b7 resets 11pm (Europe/Brussels) \u00b7 out of usage credits",
    "You\u2019ve hit your usage limit. Try again at 4:51 AM.",
    "Claude usage limit reached",
    "Out of credits - upgrade your plan",
    "rate limit exceeded \u00b7 resets in 30s",
    "5-hour limit reached \u2219 resets 3pm\n/upgrade to increase your usage limit.",
    "Your weekly limit has been reached \u00b7 resets Jan 5",
    "You've hit your limit for Opus \u00b7 resets 11pm",
])
def test_a_limit_delivered_as_the_answer_is_no_answer(text: str) -> None:
    hit = _check_output_gates(text)
    assert hit is not None and hit[0] == "rate_limit_message"
    # what the call then raises is sorted by the same form, and keeps the time the limit ends
    err = f"claude tripped output gate {hit[0]!r} (matched: {hit[1]!r})"
    assert used_up_limit(err) is ("rate limit" not in text)
    assert limit_resumes_at(err) == limit_resumes_at(text)


@pytest.mark.parametrize("text", [
    "The queue stops once you have hit your daily limit of five jobs; raise it to run more.",
    "You have hit your limit of five loans, so the desk refuses the sixth.",
    "Once you've reached your weekly limit, the library lends nothing until Monday.",
    "You've reached your word limit: cut the abstract by 40 words.",
    '{"why": "The caption reads \\"You\'ve hit your usage limit\\", which is not about the chart."}',
    "The loan counter is right: the weekly limit \u00b7 resets each Monday at 09:00.",
    "The usage limit reached in week 3 was 40 loans, and the library was never out of credits.",
    "Usage limit reached: the pump stops when the tank holds its daily limit of 40 litres.",
    "You have hit your target. The weekly limit for the rig is 20 cycles.",
    "Out of credits for the lab, the group moved to the free tier and ran it again.",
    "Daily limit reached; see table 2 for the days on which the sensor stopped.",
    "# Weekly limit reached\n\nThe figure shows the week in which each site reached its limit.",
])
def test_a_model_s_own_answer_about_limits_is_kept(text: str) -> None:
    assert _check_output_gates(text) is None


def test_a_notice_of_the_cli_that_names_only_a_limit_and_its_reset_is_no_answer() -> None:
    assert _check_output_gates("5-hour limit \u00b7 resets 11pm") is not None


def test_a_long_failure_text_is_sorted_at_once() -> None:
    import time

    start = time.perf_counter()
    for text in ("a-" * 20000 + " limit exceeded", "hit your " + "a " * 20000, "out of " * 6000):
        assert not used_up_limit(text)
    assert time.perf_counter() - start < 5


def test_the_exact_message_says_when_it_ends() -> None:
    assert limit_resumes_at(CLAUDE) == "11pm"
    assert provider._is_fatal_provider_error(_CliTransientError(CLAUDE))


# --- the finding tests: a limit stops the study, and no failure lets a finding pass as read for good ---------------------------


class _Failing(_Script):
    """A reader that answers and a code model whose requests (the tests and repairs of findings) fail with ``error``."""

    def __init__(self, error: BaseException, decide: Any = lambda n, code: [HEADLINE_FINDING]) -> None:
        super().__init__(decide)
        self.error, self.refused = error, 0

    async def chat(self, messages: Any, **kw: Any) -> str:
        if str(kw.get("node") or "").startswith("implement.finding"):
            self.refused += 1
            raise self.error
        return await super().chat(messages, **kw)


def _works() -> _Script:
    return _Script(lambda n, code: [] if "attempt" in code else [HEADLINE_FINDING], lambda rel, n: attempt(n))


def _only(record: dict[str, Any]) -> dict[str, Any]:
    (issue,) = record["issues"].values()
    return issue


@pytest.mark.asyncio
async def test_the_limit_at_a_finding_test_stops_the_study_and_the_resumed_one_tests_the_finding(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    limited = _Failing(_CliTransientError(CLAUDE))
    engine._client = limited  # type: ignore[assignment]

    async def step(state: Any) -> dict[str, Any]:
        await engine._code_review_gate(WITH_PLAN)
        return {"committed": True}

    for _ in range(cr.MAX_SEND_BACKS + cr.MAX_ROUND_RESTARTS + 1):  # however often it is resumed too early
        with pytest.raises(ModelUnavailable) as caught:
            await engine._audited("execute", step)({})
        say = str(caught.value)
        assert "usage limit was reached" in say and "after 11pm" in say and "--resume" in say
        assert "Nothing the current step decided was kept" in say
    record = cr.load(engine.quest_root)
    assert len(limited.prompts) == 1, "the code is not read again for it"
    assert not record.get("final") and not record.get("send_backs") and not record.get("finding_calls")
    assert record["round_starts"] == 0, "a stop for the limit is no round that died"
    assert _only(record)["outcome"] == "open" and _only(record)["calls"]["test"] == 0 and _only(record)["demonstrated"] is None

    engine._client = works = _works()  # type: ignore[assignment]
    assert await engine._code_review_gate(WITH_PLAN) is None
    record = cr.load(engine.quest_root)
    assert len(works.test_prompts) == 1 and _only(record)["outcome"] == "fixed"
    assert record["final"] is True and record["send_backs"] == 1


@pytest.mark.asyncio
async def test_a_pass_in_which_every_request_failed_is_not_final_and_the_finding_is_tested_later(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    engine._client = _Failing(RuntimeError("the connection was lost"))  # type: ignore[assignment]
    assert await engine._code_review_gate(WITH_PLAN) is None, "a passing failure does not stop the study"
    record = cr.load(engine.quest_root)
    assert not record.get("final") and not record.get("send_backs") and record["round_starts"] == 1
    assert record["not_tested"] == [_only(record)["id"]]

    # The run starts before anyone answered: what is open counts as open, and the record says it was never tested.
    assert await engine._code_review_gate(WITH_PLAN, final=True) is None
    record = cr.load(engine.quest_root)
    assert record["final"] is True and "1 finding(s) were never tested" in record["repairs_stopped"]
    assert cr.not_computed(engine.quest_root, engine.quest_root / "code")

    # The run is stopped and resumed: the finding is tested now, and repaired.
    engine._client = works = _works()  # type: ignore[assignment]
    assert await engine._code_review_gate(WITH_PLAN) is None
    record = cr.load(engine.quest_root)
    assert len(works.test_prompts) == 1 and _only(record)["outcome"] == "fixed" and record["final"] is True
    assert "not_tested" not in record


@pytest.mark.asyncio
@pytest.mark.parametrize("repaired", [[], ["simulate.py"]])
async def test_a_round_that_repaired_something_before_the_limit_is_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                          repaired: list[str]) -> None:
    from core import finding_repair
    from core.engine_base import ProviderUnusable

    engine = _engine(tmp_path)
    engine._client = _works()  # type: ignore[assignment]

    async def stops(env: Any) -> list[str]:
        env.changed.extend(repaired)
        raise ProviderUnusable(RuntimeError("the limit"))

    monkeypatch.setattr(finding_repair, "repair_issues", stops)
    with pytest.raises(ProviderUnusable):
        await engine._code_review_gate(WITH_PLAN)
    assert cr.load(engine.quest_root)["round_starts"] == len(repaired)


@pytest.mark.asyncio
async def test_requests_that_keep_failing_end_after_the_allowed_passes(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    engine._client = failing = _Failing(RuntimeError("the connection was lost"))  # type: ignore[assignment]
    for _ in range(cr.MAX_SEND_BACKS + cr.MAX_ROUND_RESTARTS + 3):
        await engine._code_review_gate(WITH_PLAN)
    record = cr.load(engine.quest_root)
    assert failing.refused == cr.MAX_SEND_BACKS + cr.MAX_ROUND_RESTARTS and record["final"] is True
    assert "never tested" in record["repairs_stopped"]


@pytest.mark.asyncio
async def test_a_finding_that_was_answered_is_still_final_and_not_asked_about_again(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    script = _works()
    script.undemonstrated = {"simulate.py"}  # its test passes: the finding is not shown
    engine._client = script  # type: ignore[assignment]
    for _ in range(2):
        await engine._code_review_gate(WITH_PLAN)
    record = cr.load(engine.quest_root)
    assert record["final"] is True and record["round_starts"] == 1 and record["send_backs"] == 1


def test_a_record_that_an_older_fi_called_final_is_opened_again_for_what_was_never_tested(tmp_path: Path) -> None:
    import asyncio

    engine = _engine(tmp_path)
    engine._client = _Failing(RuntimeError("the connection was lost"))  # type: ignore[assignment]
    asyncio.run(engine._code_review_gate(WITH_PLAN))
    record = cr.load(engine.quest_root)
    record.pop("not_tested")
    record.update(final=True, send_backs=1)  # what the older FI wrote after the same pass
    cr.save(engine.quest_root, record)
    engine._client = works = _works()  # type: ignore[assignment]
    asyncio.run(engine._code_review_gate(WITH_PLAN))
    assert len(works.test_prompts) == 1 and _only(cr.load(engine.quest_root))["outcome"] == "fixed"
