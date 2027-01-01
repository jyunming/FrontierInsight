"""Tests for the streaming + inactivity-timer additions to
``core/provider.py:_run_cli``.

Covers:
  - ``_parse_stream_json_line`` correctly routes text_delta, thinking_
    delta, result, error, and non-JSON inputs.
  - ``_collect_via_streaming`` aggregates text_delta events and ignores
    thinking_delta payloads (for the returned text — they still count
    for heartbeats).
  - The inactivity-watchdog kills the child when no stream events
    arrive within ``inactivity_timeout_s``, distinguishing this from
    the total-wall-clock kill.
  - The heartbeat callback receives periodic progress dicts that
    count thinking-token activity.

Uses fake subprocesses / direct calls to internal helpers — no real
``claude`` binary required.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from core.provider import (
    _CliSpec,
    _CliTransientError,
    _parse_stream_json_line,
    _run_cli,
)


# ---------------------------------------------------------------------------
# Stream-json parser
# ---------------------------------------------------------------------------


def test_parse_stream_json_text_delta_returns_text() -> None:
    raw = json.dumps({
        "type": "stream_event",
        "event": {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "hello "},
        },
    }).encode("utf-8")
    text, thinking, err, is_result = _parse_stream_json_line(raw)
    assert text == "hello "
    assert thinking == 0
    assert err is None
    assert is_result is False


def test_parse_stream_json_thinking_delta_counts_but_no_text() -> None:
    """Thinking deltas are the Sonnet 4.6 extended-thinking signal — we
    count them for heartbeat progress but they don't go into the
    aggregated answer text. Token count is rough (4 chars/token)."""
    raw = json.dumps({
        "type": "stream_event",
        "event": {
            "type": "content_block_delta",
            "delta": {"type": "thinking_delta", "thinking": "x" * 400},
        },
    }).encode("utf-8")
    text, thinking, err, is_result = _parse_stream_json_line(raw)
    assert text == ""
    assert thinking == 100  # 400 / 4
    assert err is None
    assert is_result is False


def test_parse_stream_json_result_event_captures_final_text() -> None:
    """Some claude_cli versions emit a final ``result`` envelope
    carrying the assembled text instead of (or in addition to) the
    stream of deltas. The parser must surface that body or we'd
    return an empty string — but ALSO flag the envelope so callers
    can deduplicate against streamed deltas."""
    raw = json.dumps({"type": "result", "result": "final answer body"}).encode()
    text, thinking, err, is_result = _parse_stream_json_line(raw)
    assert text == "final answer body"
    assert err is None
    assert is_result is True


def test_parse_stream_json_error_result_envelope_is_an_error_not_the_answer() -> None:
    """The envelope a failed call ends with (captured from the real claude CLI with the network down) carries the
    error sentence as its ``result``; it must come back as the error, not as text."""
    raw = json.dumps({
        "type": "result", "subtype": "success", "is_error": True,
        "result": "API Error: Can't reach the API server — check your internet or DNS (ENOTFOUND)",
    }).encode()
    text, thinking, err, is_result = _parse_stream_json_line(raw)
    assert text == ""
    assert err is not None and "ENOTFOUND" in err
    assert is_result is False
    text, _, err, _ = _parse_stream_json_line(
        json.dumps({"type": "result", "subtype": "error_max_turns"}).encode())
    assert text == "" and err == "error_max_turns"


def test_parse_stream_json_error_event_returns_error_message() -> None:
    raw = json.dumps({"type": "error", "error": "rate_limit_exceeded"}).encode()
    text, thinking, err, is_result = _parse_stream_json_line(raw)
    assert text == ""
    assert err == "rate_limit_exceeded"
    assert is_result is False


def test_parse_stream_json_non_json_line_returns_empties() -> None:
    """Pre-stream banner lines from the CLI (status messages, ANSI,
    etc.) must not crash the parser. They become silent no-ops."""
    out = _parse_stream_json_line(b"INFO some status line\n")
    assert out == ("", 0, None, False)


def test_parse_stream_json_unrelated_message_type_ignored() -> None:
    raw = json.dumps({"type": "system", "subtype": "init"}).encode()
    out = _parse_stream_json_line(raw)
    assert out == ("", 0, None, False)


def test_collect_via_streaming_deduplicates_result_envelope_after_deltas(
    tmp_path,
) -> None:
    """When the CLI emits both streamed text_deltas AND a final result
    envelope carrying the assembled text, the aggregator must NOT
    append the envelope on top of the deltas (which would double the
    answer). The envelope's text replaces the deltas (see
    tests/test_cli_answer_only.py for a stream where the two differ)."""
    import asyncio
    events = [
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "Hello "}}},
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "world"}}},
        # Final envelope carrying the SAME assembled text: it becomes the
        # answer in place of the deltas, not in addition to them.
        {"type": "result", "result": "Hello world"},
    ]
    _, spec = _make_fake_streaming_binary(tmp_path, events=events)
    result = asyncio.run(_run_cli(
        spec, "any prompt",
        timeout_s=10.0, inactivity_timeout_s=5.0,
    ))
    assert result == "Hello world"  # NOT "Hello worldHello world"


# ---------------------------------------------------------------------------
# _run_cli with a fake binary that emits stream-json
# ---------------------------------------------------------------------------


def _make_fake_streaming_binary(
    tmp_path: Path,
    *,
    events: list[dict],
    pre_delay_s: float = 0.0,
    inter_delay_s: float = 0.0,
    exit_code: int = 0,
) -> tuple[Path, _CliSpec]:
    """Build a tiny Python script that mimics a CLI emitting stream-json
    events on stdout, then exits ``exit_code``. ``pre_delay_s`` is the silence
    before the first event (used to test the inactivity timer);
    ``inter_delay_s`` paces events apart.
    """
    script = tmp_path / "fake_claude.py"
    script.write_text(
        "import json, sys, time\n"
        f"events = json.loads({json.dumps(json.dumps(events))})\n"
        f"time.sleep({pre_delay_s})\n"
        "for ev in events:\n"
        "    print(json.dumps(ev), flush=True)\n"
        f"    time.sleep({inter_delay_s})\n"
        f"sys.exit({exit_code})\n",
        encoding="utf-8",
    )
    # Use the current python as the "binary" so it works on any platform.
    spec = _CliSpec(
        argv=(sys.executable, str(script)),
        pass_prompt_via="stdin",
        output_via="stream_json",
        model_flag=None,
    )
    return script, spec


@pytest.mark.asyncio
async def test_run_cli_streaming_aggregates_text_deltas(tmp_path: Path) -> None:
    """Happy path: a stream of text_deltas comes out the other end as
    a single concatenated string, with thinking_deltas filtered out."""
    events = [
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "thinking_delta", "thinking": "internal thought"}}},
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "Hello "}}},
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "world"}}},
    ]
    _, spec = _make_fake_streaming_binary(tmp_path, events=events)
    result = await _run_cli(
        spec, "any prompt",
        timeout_s=10.0, inactivity_timeout_s=5.0,
    )
    assert result == "Hello world"


@pytest.mark.asyncio
async def test_run_cli_streaming_inactivity_timeout_fires_before_total(
    tmp_path: Path,
) -> None:
    """When the fake binary stays silent past ``inactivity_timeout_s``
    but well below the total ``timeout_s``, the watchdog must kill it
    with the inactivity-style error (NOT the total wall-clock error)."""
    _, spec = _make_fake_streaming_binary(
        tmp_path,
        events=[{"type": "stream_event", "event": {"type": "content_block_delta",
                 "delta": {"type": "text_delta", "text": "late"}}}],
        pre_delay_s=5.0,   # silent for 5 s before any output
    )
    with pytest.raises(_CliTransientError) as exc_info:
        await _run_cli(
            spec, "any prompt",
            timeout_s=30.0,         # total ceiling is generous
            inactivity_timeout_s=2.0,  # inactivity is tight
        )
    msg = str(exc_info.value)
    assert "silent for" in msg, msg


@pytest.mark.asyncio
async def test_run_cli_streaming_thinking_deltas_reset_inactivity_timer(
    tmp_path: Path,
) -> None:
    """Critical: thinking_delta events count as activity. A Sonnet 4.6
    extended-thinking span emits thousands of thinking_deltas without
    any text — the watchdog must NOT kill that, because the model IS
    making progress, just not visible progress."""
    # 6 thinking_deltas spaced 0.4 s apart (total 2.4 s of thinking),
    # then one text_delta. Total elapsed ~3 s.
    events = [
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "thinking_delta", "thinking": "ponder"}}}
        for _ in range(6)
    ] + [
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "done"}}},
    ]
    _, spec = _make_fake_streaming_binary(
        tmp_path, events=events, inter_delay_s=0.4,
    )
    # Inactivity = 1 s. Each thinking_delta arrives within 0.4 s of the
    # last, so the timer resets and never trips. Total wall-clock = 5 s
    # (generous).
    result = await _run_cli(
        spec, "any prompt",
        timeout_s=10.0, inactivity_timeout_s=1.0,
    )
    assert result == "done"


@pytest.mark.asyncio
async def test_run_cli_streaming_heartbeat_callback_invoked(
    tmp_path: Path,
) -> None:
    """The heartbeat callback should be invoked at least once during a
    multi-second streaming call so the Engine can log progress."""
    events = [
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "thinking_delta", "thinking": "x" * 400}}}
        for _ in range(8)
    ] + [
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "out"}}},
    ]
    _, spec = _make_fake_streaming_binary(
        tmp_path, events=events, inter_delay_s=0.4,
    )
    beats: list[dict] = []
    await _run_cli(
        spec, "any prompt",
        timeout_s=15.0, inactivity_timeout_s=3.0,
        heartbeat_cb=beats.append,
        node="implement",
    )
    # The watchdog fires every ~1 s; over ~3 s of streaming we should
    # see at least two beats. Each carries elapsed_s + thinking_tokens.
    assert len(beats) >= 1
    last = beats[-1]
    assert last["kind"] == "cli_progress"
    assert last["node"] == "implement"
    assert last["thinking_tokens"] > 0
    assert last["elapsed_s"] > 0


@pytest.mark.asyncio
async def test_run_cli_streaming_error_event_raises_transient(
    tmp_path: Path,
) -> None:
    """A stream-json ``error`` event surfaces as ``_CliTransientError``
    so the tenacity retry policy can react. The fake binary exits 0
    after the error event (which is what claude_cli does for some
    error classes), so the rc != 0 path doesn't catch it."""
    events = [
        {"type": "error", "error": "internal_server_error"},
    ]
    _, spec = _make_fake_streaming_binary(tmp_path, events=events)
    with pytest.raises(_CliTransientError) as exc_info:
        await _run_cli(
            spec, "any prompt",
            timeout_s=5.0, inactivity_timeout_s=3.0,
        )
    assert "internal_server_error" in str(exc_info.value)


@pytest.mark.asyncio
async def test_run_cli_streaming_error_envelope_with_nonzero_exit_raises(tmp_path: Path) -> None:
    """The real failure shape: retries, a synthetic assistant message holding the error sentence, an ``is_error``
    result envelope, exit 1. The rc != 0 path used to return that sentence as the answer because text had arrived."""
    err_text = "API Error: Can't reach the API server — check your internet or DNS (ENOTFOUND)"
    events = [
        {"type": "system", "subtype": "api_retry", "attempt": 1},
        {"type": "stream_event", "event": {"type": "content_block_delta",
                                           "delta": {"type": "text_delta", "text": err_text}}},
        {"type": "assistant", "message": {"model": "<synthetic>", "role": "assistant",
                                          "content": [{"type": "text", "text": err_text}]}},
        {"type": "result", "subtype": "success", "is_error": True, "result": err_text},
    ]
    _, spec = _make_fake_streaming_binary(tmp_path, events=events, exit_code=1)
    with pytest.raises(_CliTransientError) as exc_info:
        await _run_cli(spec, "any prompt", timeout_s=5.0, inactivity_timeout_s=3.0)
    assert "ENOTFOUND" in str(exc_info.value)


def _make_lingering_streaming_binary(
    tmp_path: Path, *, events: list[dict], post_eof_sleep_s: float,
) -> tuple[Path, _CliSpec]:
    """Like ``_make_fake_streaming_binary`` but the child closes its
    stdout (via ``sys.stdout.close()``) BEFORE sleeping for
    ``post_eof_sleep_s`` seconds and exiting. This reproduces the
    Windows-asyncio case where claude.exe streamed its full response,
    closed stdout, and then took longer than the post-EOF wait to
    actually exit. The old code killed the lingering child and threw
    away the response; the fix returns the collected text."""
    script = tmp_path / "fake_lingering.py"
    script.write_text(
        "import json, sys, time\n"
        f"events = {json.dumps(events)}\n"
        "for ev in events:\n"
        "    print(json.dumps(ev), flush=True)\n"
        "sys.stdout.close()\n"
        f"time.sleep({post_eof_sleep_s})\n",
        encoding="utf-8",
    )
    spec = _CliSpec(
        argv=(sys.executable, str(script)),
        pass_prompt_via="stdin",
        output_via="stream_json",
        model_flag=None,
    )
    return script, spec


@pytest.mark.asyncio
async def test_run_cli_streaming_preserves_result_when_child_lingers_past_reap_timeout(
    tmp_path: Path,
) -> None:
    """**The actual regression guard for the fix.**

    A Sonnet body call that streamed cleanly, closed stdout, but
    then took longer than ``post_eof_reap_timeout_s`` for the OS to
    clean up the process used to be discarded — the old code killed
    the "lingering" child and tenacity restarted the whole call
    from scratch. For an 8-minute body call that's catastrophic.

    Test design: the child sleeps ``post_eof_sleep_s`` AFTER closing
    stdout. We pin ``post_eof_reap_timeout_s`` to ``half of`` the
    sleep duration so the reap genuinely times out — that's the
    code path the fix protects. The PRE-FIX implementation would
    kill+raise here; the fix returns the text.
    """
    events = [
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "the answer is 42"}}},
    ]
    # 3 s sleep, 0.5 s reap timeout — reap WILL time out.
    _, spec = _make_lingering_streaming_binary(
        tmp_path, events=events, post_eof_sleep_s=3.0,
    )
    result = await _run_cli(
        spec, "any prompt",
        timeout_s=30.0,                # total ceiling generous
        inactivity_timeout_s=30.0,     # not under test here
        post_eof_reap_timeout_s=0.5,   # force the reap to time out
    )
    # The KEY assertion: with the fix, the reap-timeout path no
    # longer discards the streamed text. The pre-fix code would
    # have raised ``_CliTransientError("stdout closed but child
    # didn't exit within 0.5s")`` instead of returning "the answer
    # is 42". This single assert IS the regression guard.
    assert result == "the answer is 42"


# ---------------------------------------------------------------------------
# Rate-limit message detector — the OPC quest's paper.md got polluted
# ---------------------------------------------------------------------------


def test_rate_limit_marker_matcher_catches_session_limit() -> None:
    """The exact string that ended up as paper.md content during
    the OPC quest is the canonical bad case. Match must be
    case-insensitive and length-bounded."""
    from core.provider import _looks_like_rate_limit_message
    real = "You've hit your session limit · resets 2:30am (Europe/Brussels)"
    assert _looks_like_rate_limit_message(real) is not None


def test_rate_limit_marker_matcher_catches_weekly_and_unlisted_wordings() -> None:
    """Three Sonnet quests ended rc=0 with a review "accept" because the CLI's
    weekly-limit message was not in the marker list and was accepted as the
    model's answer."""
    from core.provider import _looks_like_rate_limit_message
    weekly = "You've hit your weekly limit · resets Sep 18, 10pm (Europe/Brussels)"
    assert _looks_like_rate_limit_message(weekly) is not None
    # A wording nobody listed still ends "<name> limit · resets <when>".
    assert _looks_like_rate_limit_message(
        "You've hit your team limit · resets 3am"
    ) is not None


def test_a_weekly_limit_reply_fails_the_call_and_is_not_retried() -> None:
    """The gate names what the model said, and a weekly limit cannot clear
    inside the retry window, so it must abort instead of burning retries."""
    import pytest

    from core.provider import (
        _CliSpec, _CliTransientError, _finalise_stream_content, _retry_cli_error,
    )
    weekly = "You've hit your weekly limit · resets Sep 18, 10pm (Europe/Brussels)"
    spec = _CliSpec(
        argv=("claude",), pass_prompt_via="stdin", output_via="stream_json",
    )
    with pytest.raises(_CliTransientError) as exc:
        _finalise_stream_content([weekly], spec)
    assert "weekly limit" in str(exc.value)
    assert _retry_cli_error(exc.value) is False


def test_rate_limit_marker_matcher_ignores_long_real_response() -> None:
    """A 5KB legitimate paper that happens to mention 'rate limit'
    in its body must NOT trigger the heuristic — length guard."""
    from core.provider import _looks_like_rate_limit_message
    real = "# Some paper\n\nWe discuss rate-limit policies in scheduling.\n" * 100
    assert _looks_like_rate_limit_message(real) is None


def test_rate_limit_marker_matcher_ignores_empty_and_short_unmatched() -> None:
    from core.provider import _looks_like_rate_limit_message
    # The shim now treats empty as "no rate-limit marker" (the empty
    # case is owned by a different gate). The general gate registry
    # below is the authority for catching empty output.
    assert _looks_like_rate_limit_message("") is None
    assert _looks_like_rate_limit_message("ok") is None
    assert _looks_like_rate_limit_message("the real answer to this question") is None


# ---------------------------------------------------------------------------
# Content-gate registry — every gate is named and tested individually.
# ---------------------------------------------------------------------------


def test_output_gate_registry_does_not_fire_on_empty_response() -> None:
    """Empty responses are NOT treated as transient — some legitimate
    paths (mocked-CLI unit tests asserting argv shape against an
    empty-stdout fake; engine status checks) return empty stdout, and
    the engine's execute_reflect loop handles empty result_json
    downstream. Gating empty would burn 4× retry budget for no
    upstream benefit."""
    from core.provider import _check_output_gates
    assert _check_output_gates("") is None


def test_output_gate_registry_catches_rate_limit_message() -> None:
    """The canonical OPC-quest bad string still fires, now via the
    registry, and reports the gate name so retry logs can show it."""
    from core.provider import _check_output_gates
    hit = _check_output_gates("You've hit your session limit · resets 2:30am")
    assert hit is not None
    name, _ = hit
    assert name == "rate_limit_message"


def test_output_gate_registry_catches_placeholder_response() -> None:
    """An LLM that lost the plot mid-call sometimes returns a
    placeholder — the gate catches the common patterns and triggers
    a retry rather than letting the placeholder land in paper.md."""
    from core.provider import _check_output_gates
    hit = _check_output_gates("[placeholder] please provide more context")
    assert hit is not None
    name, _ = hit
    assert name == "placeholder_response"


def test_output_gate_registry_catches_refusal() -> None:
    """A policy-classifier refusal short-circuits the response. The
    gate catches the common patterns and retries — a re-try with a
    different model (escalation) often succeeds."""
    from core.provider import _check_output_gates
    hit = _check_output_gates("I cannot assist with that request.")
    assert hit is not None
    name, _ = hit
    assert name == "refusal"


def test_output_gate_registry_ignores_long_real_response() -> None:
    """A 5KB legitimate paper that happens to contain any gate's
    marker substring in body text must NOT trigger any gate — the
    length guard is what protects against false positives on real
    paper-length content."""
    from core.provider import _check_output_gates
    body = (
        "# A real paper\n\n"
        "We discuss rate-limit policies, placeholder UX patterns, "
        "and refusal-classifier dynamics in §3.\n"
    ) * 100
    assert _check_output_gates(body) is None


def test_output_gate_registry_ignores_unmatched_short_text() -> None:
    """Short legitimate replies (e.g. a one-line confirmation from a
    micro-task call) must not trigger any gate just by being short."""
    from core.provider import _check_output_gates
    assert _check_output_gates("ok") is None
    assert _check_output_gates("the real answer to this question") is None


def test_output_gate_registry_first_match_wins() -> None:
    """Gates are tried in declaration order and the first match wins
    so the retry log can name a single gate. Rate-limit fires first
    because it's the original gate (and the OPC-quest bug pattern
    motivating the registry); the rest follow."""
    from core.provider import _OUTPUT_GATES
    names = [g.name for g in _OUTPUT_GATES]
    assert names[0] == "rate_limit_message"
    assert "placeholder_response" in names
    assert "refusal" in names


@pytest.mark.asyncio
async def test_run_cli_streaming_raises_on_rate_limit_text(tmp_path: Path) -> None:
    """When the CLI delivers the rate-limit message as a text_delta
    (not an error envelope) and exits cleanly, the engine USED TO
    happily aggregate it and write the string to paper.md. The fix
    detects the marker and raises ``_CliTransientError`` so tenacity
    retries instead of producing a 64-byte paper made of an error
    message. Regression guard for the OPC quest's corrupted paper."""
    events = [
        {"type": "stream_event", "event": {"type": "content_block_delta",
            "delta": {"type": "text_delta",
                      "text": "You've hit your session limit · resets 2:30am"}}},
    ]
    _, spec = _make_fake_streaming_binary(tmp_path, events=events)
    with pytest.raises(_CliTransientError) as exc_info:
        await _run_cli(
            spec, "any prompt",
            timeout_s=10.0, inactivity_timeout_s=5.0,
        )
    msg = str(exc_info.value)
    # The gate-registry exception names the gate that fired so retry
    # logs can attribute the trip without grepping the marker tables.
    assert "rate_limit_message" in msg
    assert "session limit" in msg

@pytest.mark.asyncio
async def test_run_cli_streaming_captures_stderr_on_no_output_reap_timeout() -> None:
    from unittest.mock import AsyncMock, MagicMock, Mock, patch
    # We mock asyncio.create_subprocess_exec to return a mock process.
    mock_proc = AsyncMock()
    mock_proc.kill = Mock()
    mock_stdin = MagicMock()
    mock_stdin.drain = AsyncMock()
    mock_proc.stdin = mock_stdin
    
    # Mock stdout to close immediately (EOF).
    mock_stdout = AsyncMock()
    mock_stdout.readline.return_value = b""
    mock_proc.stdout = mock_stdout
    
    # Mock stderr to return our error message.
    mock_stderr = AsyncMock()
    mock_stderr.read.return_value = b"fatal: API rate limit exceeded"
    mock_proc.stderr = mock_stderr
    
    # Mock wait to simulate a timeout by sleeping longer than the timeout.
    async def mock_wait():
        await asyncio.sleep(5.0)
        return 0
    mock_proc.wait = mock_wait

    spec = _CliSpec(
        argv=(sys.executable,),
        pass_prompt_via="stdin",
        output_via="stream_json",
        model_flag=None,
    )

    with patch("core.provider.asyncio.create_subprocess_exec", return_value=mock_proc):
        with pytest.raises(_CliTransientError) as exc_info:
            await _run_cli(
                spec, "any prompt",
                timeout_s=30.0,
                inactivity_timeout_s=30.0,
                post_eof_reap_timeout_s=0.1,  # short timeout
            )
        assert "fatal: API rate limit exceeded" in str(exc_info.value)
        assert "no output collected" in str(exc_info.value)





@pytest.mark.asyncio
async def test_an_account_error_the_cli_names_is_not_retried_and_stops_the_model(tmp_path: Path) -> None:
    """The claude CLI names the kind of a failed call in its stream (an assistant message with ``error``). An account
    error (here: no credit left; the text is neutral on purpose, so only the named kind can sort it) is a limit that does
    not clear: not retried, and the model is not asked again in the run. A network failure is still retried."""
    from core.provider import ProviderLimitError, _is_fatal_provider_error, _retry_cli_error, _stays_unusable

    said = "The account cannot be charged for this request."
    events = [
        {"type": "assistant", "message": {"model": "<synthetic>", "role": "assistant",
                                          "content": [{"type": "text", "text": said}]}, "error": "billing_error"},
        {"type": "result", "subtype": "success", "is_error": True, "result": said},
    ]
    _, spec = _make_fake_streaming_binary(tmp_path, events=events, exit_code=1)
    with pytest.raises(ProviderLimitError) as caught:
        await _run_cli(spec, "any prompt", timeout_s=5.0, inactivity_timeout_s=3.0)
    err = caught.value
    assert "billing_error" in str(err)
    assert not _retry_cli_error(err) and _stays_unusable(err) and _is_fatal_provider_error(err)
    # the same shape for a passing failure: retried as before
    events[0]["error"] = "server_error"
    (tmp_path / "b").mkdir()
    _, spec = _make_fake_streaming_binary(tmp_path / "b", events=events, exit_code=1)
    with pytest.raises(_CliTransientError) as caught:
        await _run_cli(spec, "any prompt", timeout_s=5.0, inactivity_timeout_s=3.0)
    assert not isinstance(caught.value, ProviderLimitError) and _retry_cli_error(caught.value)


def test_the_clis_own_no_credit_sentence_sorts_as_a_limit_when_only_text_reaches_fi() -> None:
    from core.provider import _is_fatal_provider_error, _retry_cli_error, _stays_unusable

    # the failure as one run logged it: the claude CLI, an API key with no credit left
    err = _CliTransientError("claude.EXE exited rc=1 (stream error: Credit balance is too low): ")
    assert not _retry_cli_error(err) and _stays_unusable(err) and _is_fatal_provider_error(err)


@pytest.mark.asyncio
async def test_an_account_error_the_cli_names_is_raised_on_every_way_the_stream_ends(tmp_path: Path) -> None:
    """Named alone and then exit 0 (no error envelope), or named and then silent until FI's inactivity limit: still a
    limit, never an answer and never retried."""
    from core.provider import ProviderLimitError, _retry_cli_error

    named = {"type": "assistant", "message": {"model": "<synthetic>", "role": "assistant",
                                              "content": [{"type": "text", "text": "It cannot go on."}]},
             "error": "authentication_failed"}
    _, spec = _make_fake_streaming_binary(tmp_path, events=[named], exit_code=0)
    with pytest.raises(ProviderLimitError) as caught:
        await _run_cli(spec, "any prompt", timeout_s=5.0, inactivity_timeout_s=3.0)
    assert "authentication_failed" in str(caught.value) and not _retry_cli_error(caught.value)
    (tmp_path / "hang").mkdir()
    _, spec = _make_fake_streaming_binary(tmp_path / "hang", events=[named], inter_delay_s=30.0)
    with pytest.raises(ProviderLimitError):
        await _run_cli(spec, "any prompt", timeout_s=20.0, inactivity_timeout_s=2.0)


GATEWAY_PAGE = "Failed to authenticate. API Error: 403 Attention Required! | A Gateway"


def _refused(said: str) -> list[dict]:
    return [{"type": "assistant", "message": {"model": "<synthetic>", "role": "assistant",
                                              "content": [{"type": "text", "text": said}]},
             "error": "authentication_failed"},
            {"type": "result", "subtype": "success", "is_error": True, "result": said}]


@pytest.mark.asyncio
async def test_a_call_refused_before_the_service_answered_is_retried_after_long_waits(tmp_path: Path) -> None:
    """The CLI names it ``authentication_failed``, but the answer it quotes is a page, not the service's error object:
    the account was never asked, so the run does not pause and FI does not remember the model as unusable."""
    from core.provider import (ProviderLimitError, _CliBlockedError, _cli_retry_wait, _is_fatal_provider_error,
                               _retry_cli_error, _stays_unusable)

    _, spec = _make_fake_streaming_binary(tmp_path, events=_refused(GATEWAY_PAGE), exit_code=1)
    with pytest.raises(_CliBlockedError) as caught:
        await _run_cli(spec, "any prompt", timeout_s=5.0, inactivity_timeout_s=3.0)
    err = caught.value
    assert not isinstance(err, ProviderLimitError)
    # tried again and not remembered; once the tries are spent the step that asked is not kept (the model cannot be used now)
    assert _retry_cli_error(err) and not _stays_unusable(err) and _is_fatal_provider_error(err)

    class _State:
        def __init__(self, exc: BaseException) -> None:
            self.outcome = type("O", (), {"exception": lambda self: exc})()
            self.attempt_number = 1

    for _ in range(20):
        assert 180.0 <= _cli_retry_wait(_State(err)) <= 300.0


@pytest.mark.parametrize("said", [
    'Failed to authenticate. API Error: 401 {"type":"error","error":{"type":"authentication_error","message":"expired"}}',
    'Failed to authenticate. API Error: 403 {"type":"error","error":{"type":"permission_error","message":"revoked"}}',
    "Failed to authenticate. API Error: 401 Unauthorized",
    "Not logged in. Please run /login",
    "It cannot go on.",
    "Failed to authenticate. API Error: 403",
    "Failed to authenticate. API Error: 403 invalid api key",
])
def test_a_refused_sign_in_still_pauses_the_run_at_once(said: str) -> None:
    """Known positives: the service's own refusal (its error object, or a 401) and a failure that quotes no answer keep
    the rule that an account error the CLI names is never retried."""
    from core.provider import ProviderLimitError, _cli_failure, _retry_cli_error, _stays_unusable

    err = _cli_failure(f"claude exited rc=1 (stream error: {said}): ", "authentication_failed", said)
    assert isinstance(err, ProviderLimitError) and not _retry_cli_error(err) and _stays_unusable(err)


def test_only_the_line_that_named_the_failure_is_read_for_a_block() -> None:
    """A quoted answer elsewhere in the failure's text (the tail of stderr, an earlier request) decides nothing."""
    from core.provider import ProviderLimitError, _cli_failure

    err = _cli_failure("claude exited rc=1 (Not logged in): Earlier request: API Error: 503 unavailable",
                       "authentication_failed", "Not logged in")
    assert isinstance(err, ProviderLimitError)
    assert isinstance(_cli_failure(f"claude exited rc=1 ({GATEWAY_PAGE}): ", "authentication_failed"), ProviderLimitError)
    # and a sign-in hint in stderr does not undo a block the naming line shows
    from core.provider import _CliBlockedError

    assert isinstance(_cli_failure(f"claude exited rc=1 ({GATEWAY_PAGE}): tip: run '/login' to switch accounts",
                                   "authentication_failed", GATEWAY_PAGE), _CliBlockedError)


@pytest.mark.asyncio
async def test_a_blocked_call_is_tried_again_by_the_client_and_answers(tmp_path: Path, monkeypatch) -> None:
    """Through the client's own retry loop: two blocked calls, then the answer; the waits are the long ones and the
    quest never sees a failure."""
    import core.provider as provider
    from core.config import ProviderConfig

    count = tmp_path / "count"
    script = tmp_path / "stand_in.py"
    script.write_text(
        "import json, sys, pathlib\n"
        "sys.stdin.read()\n"
        f"c = pathlib.Path({str(count)!r}); n = int(c.read_text()) if c.exists() else 0; c.write_text(str(n + 1))\n"
        f"events = json.loads({json.dumps(json.dumps(_refused(GATEWAY_PAGE)))})\n"
        "if n < 2:\n"
        "    for ev in events:\n"
        "        print(json.dumps(ev), flush=True)\n"
        "    sys.exit(1)\n"
        "print(json.dumps({'type': 'assistant', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'the answer'}]}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': 'the answer'}), flush=True)\n",
        encoding="utf-8")
    spec = _CliSpec(argv=(sys.executable, str(script)), pass_prompt_via="stdin", output_via="stream_json", model_flag=None)
    real_run, real_sleep, waits = provider._run_cli, asyncio.sleep, []

    async def run(_spec, *a, **k):
        return await real_run(spec, *a, **k)

    async def sleep(seconds, *a, **k):
        if seconds >= 1.5:
            waits.append(seconds)
            return await real_sleep(0)
        return await real_sleep(seconds, *a, **k)

    monkeypatch.setattr(provider, "_run_cli", run)
    monkeypatch.setattr(provider.asyncio, "sleep", sleep)
    monkeypatch.setattr(provider.shutil, "which", lambda *_a, **_k: sys.executable)
    client = provider.LLMClient(provider.resolve_endpoint(ProviderConfig(name="claude_cli", model="some-model")))
    try:
        assert await client.chat([{"role": "user", "content": "hi"}]) == "the answer"
    finally:
        await client.aclose()
    assert count.read_text() == "3" and len(waits) == 2 and all(180.0 <= w <= 300.0 for w in waits)


def test_a_page_in_front_of_the_service_does_not_excuse_another_account_error() -> None:
    from core.provider import ProviderLimitError, _cli_failure

    err = _cli_failure(f"claude exited rc=1 (stream error: {GATEWAY_PAGE}): ", "billing_error", GATEWAY_PAGE)
    assert isinstance(err, ProviderLimitError)


@pytest.mark.asyncio
async def test_an_answer_still_arriving_is_not_killed_at_the_step_s_limit_and_a_silent_call_is(tmp_path: Path) -> None:
    """A claude call that had written 41,660 characters was killed at the step's 300 s, while the same step read by an HTTP
    model has four times its limit as long as the answer keeps coming. What catches a hang is the limit on silence."""
    from unittest.mock import patch

    from core.provider import LLMClient, ResolvedEndpoint

    events = [{"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "a"}}}
              for _ in range(10)]
    _, spec = _make_fake_streaming_binary(tmp_path, events=events, inter_delay_s=0.5)
    client = LLMClient(ResolvedEndpoint(base_url="", model="m", api_key="x", transport="cli", cli_spec=spec),
                       cli_timeout_s=2.0, cli_inactivity_timeout_s=3.0)
    assert await client.chat([{"role": "user", "content": "hi"}], node="claim_check") == "a" * 10
    (tmp_path / "silent").mkdir()
    _, hung = _make_fake_streaming_binary(tmp_path / "silent", events=events, pre_delay_s=60.0)
    client = LLMClient(ResolvedEndpoint(base_url="", model="m", api_key="x", transport="cli", cli_spec=hung),
                       cli_timeout_s=2.0, cli_inactivity_timeout_s=1.0)
    with patch("core.provider._cli_retry_wait", lambda _state: 0), pytest.raises(_CliTransientError, match="silent for"):
        await client.chat([{"role": "user", "content": "hi"}], node="claim_check")


@pytest.mark.asyncio
async def test_with_the_silence_limit_off_a_hung_call_ends_at_the_step_s_own_limit(tmp_path: Path) -> None:
    """``cli_inactivity_timeout_s: null`` leaves the total alone to end a hang, so it must not be four times as long."""
    from unittest.mock import patch

    from core.provider import LLMClient, ResolvedEndpoint

    _, hung = _make_fake_streaming_binary(tmp_path, events=[], pre_delay_s=60.0)
    client = LLMClient(ResolvedEndpoint(base_url="", model="m", api_key="x", transport="cli", cli_spec=hung),
                       cli_timeout_s=1.0, cli_inactivity_timeout_s=None)
    limits: list[float] = []
    real = __import__("core.provider", fromlist=["_run_cli"])._run_cli

    async def spy(*a, **kw):  # noqa: ANN002, ANN003
        limits.append(kw["timeout_s"])
        return await real(*a, **kw)

    with patch("core.provider._run_cli", spy), patch("core.provider._cli_retry_wait", lambda _state: 0), \
            pytest.raises(_CliTransientError, match="wall-clock"):
        await client.chat([{"role": "user", "content": "hi"}], node="claim_check")
    assert limits[0] == 1.0 and max(limits) < 4.0
