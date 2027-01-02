"""A study that a model's usage limit ended goes on by itself when the limit is over within a few hours (core/limit_wait.py)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import launch
from core import limit_wait
from core.engine import ModelUnavailable
from core.provider import ProviderLimitError, _CliTransientError
from tests.test_engine_smoke import _fake_response_for, smoke_config  # noqa: F401 -- the engine smoke test's config

CODEX = ("C:\\Users\\x\\AppData\\Roaming\\npm\\codex.CMD exited rc=1: You\u2019ve hit your usage limit. Upgrade to Pro "
         "(https://chatgpt.com/explore/pro), visit https://chatgpt.com/settings/usage to purchase more credits or try again "
         "at {when}. (stderr: Reading prompt from stdin...)")
CLAUDE = "You've hit your session limit \u00b7 resets {when}"
NOW = dt.datetime(2027, 1, 2, 12, 48, 41).astimezone()          # on this computer's clock, as the provider's program writes it


def _at(month: int, day: int, hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(2027, month, day, hour, minute).astimezone()


@pytest.mark.parametrize("text, when", [
    (CODEX.format(when="2:53 PM"), _at(1, 2, 14, 53)),
    (CODEX.format(when="Jan 2nd, 2027 2:53 PM"), _at(1, 2, 14, 53)),
    (CODEX.format(when="Jan 5th, 2027 12:10 AM"), _at(1, 5, 0, 10)),
    (CODEX.format(when="9:00 AM"), _at(1, 3, 9)),
    (CODEX.format(when="12:48 PM"), _at(1, 2, 12, 48)),                       # the minute that runs now
    (CLAUDE.format(when="5pm"), _at(1, 2, 17)),
    (CLAUDE.format(when="Jan 5, 3pm"), _at(1, 5, 15)),
    (CLAUDE.format(when="16:30"), _at(1, 2, 16, 30)),
    (CLAUDE.format(when="2:30pm (Nowhere/Land)"), None),
    (CLAUDE.format(when="Monday 5pm"), None),
    (CLAUDE.format(when="5"), None),
    (CLAUDE.format(when="25:10"), None),
    (CLAUDE.format(when="Feb 30, 3pm"), None),
    (CLAUDE.format(when="in 3 hours"), None),
    ("You've hit your usage limit.", None),
])
def test_when_a_limit_ends_is_read_from_the_providers_own_text(text: str, when: dt.datetime | None) -> None:
    assert limit_wait.ends_at(text, NOW) == when


@pytest.mark.parametrize("text, now, when", [
    (CLAUDE.format(when="2:30pm (UTC)"), (1, 2, 11, 48), (1, 2, 14, 30)),
    (CODEX.format(when="3:30 AM (UTC)"), (1, 2, 1, 0), (1, 2, 3, 30)),
    (CLAUDE.format(when="2:30pm (Europe/Brussels)"), (1, 2, 11, 48), (1, 2, 13, 30)),
    (CLAUDE.format(when="3:30am (Europe/Brussels)"), (3, 28, 0, 30), (3, 28, 1, 30)),     # the clocks go forward at 1:00 UTC
])
def test_a_time_with_its_zone_is_read_in_that_zone(text: str, now: tuple[int, ...], when: tuple[int, ...]) -> None:
    got = limit_wait.ends_at(text, dt.datetime(2027, *now, tzinfo=dt.timezone.utc))
    assert got == dt.datetime(2027, *when, tzinfo=dt.timezone.utc)


def _stop(text: str) -> ModelUnavailable:
    stop = ModelUnavailable("the limit was reached")
    stop.__cause__ = ProviderLimitError(text, provider="codex_cli", model="m")
    return stop


def test_only_a_usage_limit_that_ends_soon_is_waited_for() -> None:
    assert limit_wait.goes_on_at(_stop(CODEX.format(when="2:53 PM")), NOW) == _at(1, 2, 14, 55)
    assert limit_wait.goes_on_at(_stop(CODEX.format(when="Jan 5th, 2027 12:10 AM")), NOW) is None, "a week's limit"
    assert limit_wait.goes_on_at(_stop("You've hit your usage limit."), NOW) is None
    assert limit_wait.goes_on_at(_stop("codex exited rc=1: Please log out and sign in again. Try again at 2:53 PM."), NOW) is None
    assert limit_wait.goes_on_at(_stop("Your credit balance is too low \u00b7 resets 2:53 PM"), NOW) is None
    assert limit_wait.goes_on_at(RuntimeError(CODEX.format(when="2:53 PM")), NOW) is None
    assert limit_wait.goes_on_at(ModelUnavailable("no cause"), NOW) is None


def _runs(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> tuple[list[dict[str, Any]], list[dt.datetime]]:
    """``launch.run_one`` with the run itself replaced: what each start was given, and until when it waited."""
    given: list[dict[str, Any]] = []
    waited: list[dt.datetime] = []

    async def once(cfg: Any, *, started: list[Any], **kw: Any) -> dict[str, object]:
        given.append(kw)
        out = outcomes.pop(0)
        if out != "before the engine":
            started.append(MagicMock(quest_id="1790000009-a-study-9a9a9a", fi_dir=Path("no-such-folder")))
        if isinstance(out, Exception):
            raise out
        return out

    async def wait(when: dt.datetime) -> None:
        waited.append(when)

    monkeypatch.setattr(launch, "_run_once", once)
    monkeypatch.setattr(launch, "_wait_until", wait)
    monkeypatch.setattr(launch, "_now", lambda: NOW)
    return given, waited


@pytest.mark.asyncio
async def test_the_study_goes_on_as_a_resume_would(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    given, waited = _runs(monkeypatch, [_stop(CODEX.format(when="2:53 PM")), {"quest_id": "done"}])
    engine = MagicMock(fleet=3)
    got = await launch.run_one("cfg", supervisor=None, engine=engine, reopen=True, from_step="write", approved_by="me")
    assert got == {"quest_id": "done"} and waited == [_at(1, 2, 14, 55)]
    assert given[0]["engine"] is engine and given[0]["from_step"] == "write" and given[0]["reopen"] is True
    assert given[1]["engine"] is None and given[1]["resume_quest_id"] == "1790000009-a-study-9a9a9a"
    assert given[1]["from_step"] is None and given[1]["reopen"] is False, "the step is not run again from its start"
    assert given[1]["fleet"] == 3 and given[1]["approved_by"] == "me"
    assert "goes on by itself at" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_a_study_of_a_fleet_that_waits_gives_its_place_to_another(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    _runs(monkeypatch, [_stop(CODEX.format(when="2:53 PM")), {"quest_id": "done"}])
    place, free = asyncio.Semaphore(1), []

    async def wait(when: dt.datetime) -> None:
        free.append(not place.locked())

    monkeypatch.setattr(launch, "_wait_until", wait)
    async with place:
        await launch.run_one("cfg", supervisor=None, engine=MagicMock(fleet=1), place=place)
        assert free == [True] and place.locked()
    assert not place.locked()


def test_an_engine_that_is_gone_closes_no_log_but_its_own(smoke_config: Any) -> None:  # noqa: F811
    from core.engine import Engine, _close_quest_logger

    first = Engine(smoke_config)
    _close_quest_logger(first.quest_id)                                      # as the end of its run does
    second = Engine(smoke_config, resume_quest_id=first.quest_id)
    first.__del__()
    assert second._log.handlers
    second._log.info("still written")
    assert "still written" in (second.fi_dir / "run.log").read_text(encoding="utf-8")
    second.__del__()
    assert not second._log.handlers


@pytest.mark.asyncio
async def test_a_stop_that_no_wait_ends_is_raised_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    for stop in (_stop("You've hit your usage limit."), ValueError("a fault")):
        given, waited = _runs(monkeypatch, [stop])
        with pytest.raises(type(stop)):
            await launch.run_one("cfg", supervisor=None)
        assert len(given) == 1 and waited == []


@pytest.mark.asyncio
async def test_a_whole_study_stopped_at_its_review_ends_with_its_paper(
    smoke_config: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],  # noqa: F811
) -> None:
    asked: list[str] = []
    cards: list[Any] = []
    waited: list[dt.datetime] = []

    async def chat(self: Any, messages: Any, **kw: Any) -> str:
        node = str(kw.get("node") or "")
        asked.append(node)
        if node == "review" and asked.count("review") == 1:
            soon = dt.datetime.now() + dt.timedelta(hours=1)
            raise _CliTransientError(CODEX.format(when=soon.strftime("%I:%M %p").lstrip("0")))
        return _fake_response_for(messages[-1]["content"])

    async def wait(when: dt.datetime) -> None:
        waited.append(when)
        root = next(p.parent for p in Path(smoke_config.output.output_dir).glob("*/quest_failed.md"))
        cards.extend([crash_kind.read(root / ".fi"), *todo.waiting(root)])
        assert "To continue" not in capsys.readouterr().err, "a study that goes on by itself is not said to have stopped"

    from core import crash_kind, todo

    monkeypatch.setattr("core.engine.LLMClient.chat", chat)
    monkeypatch.setattr(launch, "_wait_until", wait)
    from core.provider import ProxySupervisor

    summary = await launch.run_one(smoke_config, supervisor=ProxySupervisor())
    root = Path(str(summary["quest_root"]))
    assert len(waited) == 1 and asked.count("review") == 2 and asked.count("plan") == 1, "only the step that stopped ran again"
    assert cards[0]["title"] == "The study waits for a usage limit to end" and "goes on by itself at" in cards[0]["do"]
    assert any("goes on by itself at" in c.recommended for c in cards[1:])
    assert (root / "frontier_insight_summary.json").is_file() and Path(str(summary["paper_md"])).is_file()
    assert not (root / "quest_failed.md").exists()
