"""ProxySupervisor concurrency: per-key locking (PR-12).

The supervisor reference-counts localhost proxy subprocesses. It used a single
global lock held across the up-to-60s ``_spawn`` warmup, so in a --fleet one
provider's proxy startup blocked every other provider's acquire. Per-key locks
let different providers warm up concurrently while still preventing a
double-spawn of the same proxy.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from core.provider import ProxySupervisor, _ProxyHandle


class _FakeProc:
    def __init__(self) -> None:
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout=None):  # noqa: ANN001
        return 0

    def kill(self) -> None:
        self.killed = True


@pytest.mark.asyncio
async def test_different_providers_spawn_concurrently():
    """Two DIFFERENT providers must be able to spawn at the same time. The
    barrier requires both _spawn calls to be in flight simultaneously — if the
    old global lock still serialized them, the first would block forever at the
    barrier and this test would fail with BrokenBarrierError."""
    sup = ProxySupervisor()
    barrier = threading.Barrier(2, timeout=5)

    def fake_spawn(key: str) -> _ProxyHandle:
        barrier.wait()  # proves both spawns overlap
        return _ProxyHandle(name="p", port=1234, proc=_FakeProc())

    sup._spawn = fake_spawn  # type: ignore[method-assign]

    a, b = await asyncio.gather(
        sup.acquire("claude_code"),
        sup.acquire("github_copilot_cli"),
    )
    assert a is not b
    assert a.refcount == 1 and b.refcount == 1


@pytest.mark.asyncio
async def test_same_provider_spawns_once_and_shares_handle():
    """Concurrent acquires of the SAME provider must spawn exactly one proxy
    and share the handle (refcount 2) — no double-spawn."""
    sup = ProxySupervisor()
    spawns: list[str] = []

    def fake_spawn(key: str) -> _ProxyHandle:
        spawns.append(key)
        return _ProxyHandle(name="p", port=4321, proc=_FakeProc())

    sup._spawn = fake_spawn  # type: ignore[method-assign]

    a, b = await asyncio.gather(
        sup.acquire("claude_code"),
        sup.acquire("claude_code"),
    )
    assert a is b
    assert a.refcount == 2
    assert spawns == ["claude_code"], "the proxy must be spawned exactly once"


@pytest.mark.asyncio
async def test_release_terminates_at_zero_and_respawns_after():
    sup = ProxySupervisor()
    procs: list[_FakeProc] = []

    def fake_spawn(key: str) -> _ProxyHandle:
        proc = _FakeProc()
        procs.append(proc)
        return _ProxyHandle(name="p", port=5555, proc=proc)

    sup._spawn = fake_spawn  # type: ignore[method-assign]

    await sup.acquire("claude_code")
    await sup.release("claude_code")
    assert procs[0].terminated is True

    # Handle was removed at refcount 0, so the next acquire respawns.
    await sup.acquire("claude_code")
    assert len(procs) == 2


@pytest.mark.asyncio
async def test_refcount_holds_proxy_until_last_release():
    sup = ProxySupervisor()
    procs: list[_FakeProc] = []
    sup._spawn = lambda key: (  # type: ignore[method-assign]
        procs.append(_FakeProc()) or _ProxyHandle(name="p", port=6, proc=procs[-1])
    )

    await sup.acquire("claude_code")
    await sup.acquire("claude_code")  # refcount 2, still one proc
    await sup.release("claude_code")
    assert procs[0].terminated is False, "still one holder — must not terminate"
    await sup.release("claude_code")
    assert procs[0].terminated is True


@pytest.mark.asyncio
async def test_alias_shares_canonical_handle():
    """github_copilot_vscode canonicalizes to github_copilot_cli — the two
    aliases must share one proxy, not spawn two."""
    sup = ProxySupervisor()
    spawns: list[str] = []
    sup._spawn = lambda key: (  # type: ignore[method-assign]
        spawns.append(key) or _ProxyHandle(name="p", port=7, proc=_FakeProc())
    )

    a = await sup.acquire("github_copilot_cli")
    b = await sup.acquire("github_copilot_vscode")
    assert a is b
    assert a.refcount == 2
    assert len(spawns) == 1


@pytest.mark.asyncio
async def test_a_proxy_started_for_an_asker_stopped_meanwhile_is_stopped_too():
    """A model call cut for time while its proxy was still starting: the start finishes in its thread, and the proxy
    no one holds is stopped, not left running; a later acquire starts a fresh one."""
    import time

    sup = ProxySupervisor()
    procs: list[_FakeProc] = []

    def slow_spawn(key: str) -> _ProxyHandle:
        time.sleep(0.5)
        procs.append(_FakeProc())
        return _ProxyHandle(name="p", port=8, proc=procs[-1])

    sup._spawn = slow_spawn  # type: ignore[method-assign]
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1):
            await sup.acquire("claude_code")
    for _ in range(100):
        if procs and procs[0].terminated:
            break
        await asyncio.sleep(0.05)
    assert procs and procs[0].terminated, "the proxy started for no one is stopped"
    assert "claude_code" not in sup._handles
    held = await sup.acquire("claude_code")
    assert held.proc is procs[1] and held.refcount == 1


@pytest.mark.asyncio
async def test_a_proxy_started_for_an_asker_stopped_before_it_was_kept_is_stopped_too():
    """The start finished, but the asker was stopped while it waited to keep the proxy: the proxy is not left running
    with no holder, and nothing is kept for it."""
    import threading

    sup = ProxySupervisor()
    procs: list[_FakeProc] = []
    go = threading.Event()

    def spawn(key: str) -> _ProxyHandle:
        procs.append(_FakeProc())
        go.wait(10)
        return _ProxyHandle(name="p", port=8, proc=procs[-1])

    sup._spawn = spawn  # type: ignore[method-assign]
    task = asyncio.ensure_future(sup.acquire("claude_code"))
    for _ in range(100):
        if procs:
            break
        await asyncio.sleep(0.02)
    await sup._lock.acquire()  # the start is under way; the bookkeeping lock is taken before it returns
    go.set()
    await asyncio.sleep(0.2)  # the start has returned; the asker waits for the lock
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    sup._lock.release()
    for _ in range(100):
        if procs and procs[0].terminated:
            break
        await asyncio.sleep(0.05)
    assert procs and procs[0].terminated, "the proxy started for no one is stopped"
    assert "claude_code" not in sup._handles


def test_spawn_resolves_npx_through_pathext(monkeypatch: pytest.MonkeyPatch) -> None:
    """``subprocess.Popen(["npx", ...])`` does not honor PATHEXT on Windows
    -- it raises FileNotFoundError even when npx.CMD is on PATH, reproduced
    directly against a real PATH on a dev box with Node installed. ``_spawn``
    must resolve argv[0] via shutil.which first, the same fix already applied
    to the CLI-exec transports (claude_cli/codex_cli/...) for the identical
    gap."""
    import core.provider as provider_mod

    captured_cmd: list[str] = []

    def fake_which(name: str) -> str | None:
        return r"C:\Program Files\nodejs\npx.CMD" if name == "npx" else name

    class FakeTree:
        def __init__(self, cmd, **kw):  # noqa: ANN001
            captured_cmd.extend(cmd)
            self.proc = _FakeProc()

    monkeypatch.setattr(provider_mod.shutil, "which", fake_which)
    monkeypatch.setattr(provider_mod, "ProcessTree", FakeTree)
    monkeypatch.setattr(provider_mod, "_wait_for_openai_endpoint", lambda port, timeout_s=60: None)

    sup = ProxySupervisor()
    sup._spawn("github_copilot_cli")

    assert captured_cmd[0] == r"C:\Program Files\nodejs\npx.CMD"
    assert captured_cmd[1:3] == ["copilot-api@latest", "start"]


def test_spawn_leaves_unresolvable_binary_name_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    """When shutil.which can't find the binary at all, `_spawn` must still
    pass the original bare name through to Popen -- so the existing
    FileNotFoundError handler reports the real, recognizable name
    ("npx" / "poetry") in its RuntimeError instead of a resolved-to-None
    placeholder."""
    import core.provider as provider_mod

    monkeypatch.setattr(provider_mod.shutil, "which", lambda name: None)

    def fake_tree(cmd, **kw):  # noqa: ANN001
        raise FileNotFoundError()

    monkeypatch.setattr(provider_mod, "ProcessTree", fake_tree)

    sup = ProxySupervisor()
    with pytest.raises(RuntimeError, match="'npx' not found on PATH"):
        sup._spawn("github_copilot_cli")
