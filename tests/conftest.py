"""Make the repo root importable so `from core...` works inside tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Files under fixtures/ are data the tests read (some are a real quest's own test files), never tests to collect.
collect_ignore_glob = ["fixtures/*"]

# On Windows the first platform.uname() runs ``ver`` through subprocess.run, and the
# PDF reader (pypdfium2) calls it on its first import. A test that replaces
# subprocess.run with a fake pandoc would record that call as a pandoc command when the
# paper's page count is the first import of the reader in the process. Asked once here,
# the answer is cached and no later call runs a command.
import platform  # noqa: E402

platform.uname()

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NETWORK_LEAKS: dict[str, list[str]] = {}


@pytest.fixture(autouse=True)
def _no_coding_agent_found(monkeypatch):
    """``engine.code_writer: auto`` (the default) picks the coding agent when its command-line tool is installed: a test
    must not depend on whether this machine has ``claude``, ``codex`` or ``agy``. None is found unless a test says so."""
    from core import agent_runners

    monkeypatch.setattr(agent_runners, "_program_on_path", lambda _program: None)


@pytest.fixture(autouse=True)
def _no_real_network(request, monkeypatch):
    """No test reaches a real server through httpx.

    FI's retrieval code is best-effort by design: a failed request is logged
    and returns nothing. So a test that forgets to mock a request does not
    fail — it quietly depends on whether the machine is online and whether
    Crossref or Europe PMC answered, and it is slower. Such requests are
    refused here (the code under test sees a connection error, exactly as it
    would offline) and listed at the end of the run so they can be mocked.
    Loopback stays open for tests that start a local server;
    ``httpx.MockTransport`` never reaches this layer.
    ``FI_TEST_ALLOW_NETWORK=1`` lifts the block for a deliberate live run.
    """
    import os

    if os.environ.get("FI_TEST_ALLOW_NETWORK") == "1":
        return
    import httpx

    real_sync = httpx.HTTPTransport.handle_request
    real_async = httpx.AsyncHTTPTransport.handle_async_request

    def _refuse(req):
        _NETWORK_LEAKS.setdefault(request.node.nodeid, []).append(
            f"{req.method} {req.url.scheme}://{req.url.host}{req.url.path}"
        )
        return httpx.ConnectError("real network is disabled in tests", request=req)

    def handle(self, req):
        if (req.url.host or "") in _LOOPBACK_HOSTS:
            return real_sync(self, req)
        raise _refuse(req)

    async def handle_async(self, req):
        if (req.url.host or "") in _LOOPBACK_HOSTS:
            return await real_async(self, req)
        raise _refuse(req)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)


def pytest_collection_modifyitems(config, items):
    """``FI_TEST_SHARD=k/n`` keeps only the test files whose path hashes to shard ``k`` of ``n``.

    CI splits the fast tier across parallel jobs this way; together the ``n`` shards run every test exactly once.
    Whole files stay together (as with ``--dist loadfile``). The hash is ``zlib.crc32`` of the file's path relative
    to the repo with ``/`` separators, so every xdist worker picks the same files and the ``n`` shards of one OS
    together cover every file once. Unset: no-op.
    """
    import os
    import zlib

    spec = os.environ.get("FI_TEST_SHARD", "").strip()
    if not spec:
        return
    k, n = (int(x) for x in spec.split("/"))
    if not 0 <= k < n:
        raise pytest.UsageError(f"FI_TEST_SHARD={spec!r}: expected k/n with 0 <= k < n")
    keep, drop = [], []
    for item in items:
        rel = Path(str(item.path)).resolve().relative_to(ROOT).as_posix()
        (keep if zlib.crc32(rel.encode()) % n == k else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


def pytest_terminal_summary(terminalreporter):
    if not _NETWORK_LEAKS:
        return
    terminalreporter.section("real network requests refused")
    for nodeid, urls in sorted(_NETWORK_LEAKS.items()):
        shown = sorted(set(urls))
        terminalreporter.write_line(f"{nodeid}: {len(urls)} request(s)")
        for url in shown[:5]:
            terminalreporter.write_line(f"    {url}")


@pytest.fixture(autouse=True)
def _no_clean_venv_check(request, monkeypatch):
    """The engine tries code/ in a fresh venv with a real pip install before it writes; no engine test does that
    (slow, needs the network). tests/test_code_project.py exercises the real check itself."""
    if request.module.__name__.endswith("test_code_project"):
        return
    import core.code_project as _cp

    monkeypatch.setattr(_cp, "verify", lambda *a, **k: {"ok": True, "says": "stub"})


#: Tests whose point is the exact order of the scripted replies at the plan step (a list of replies handed out one by one):
#: the reading of the topic is one more call there and would shift every reply after it, so they run without it. Every
#: other test runs with the reading on, and the shared fakes (tests/test_engine_smoke.py ``_fake_response_for``) answer it.
_SCRIPTED_AT_THE_PLAN_STEP = (
    "test_plan", "test_plan_sources_way_forward", "test_oracle_review", "test_search_block_guards",
    "test_search_block_asked", "test_protocol_part_asked",
)


#: Tests whose fake model takes the first call that is not a request for a part as the plan's draft: the reading of the topic
#: made before the plan would be taken for it.
_FIRST_REPLY_IS_THE_PLAN = (
    "test_drafted_search_block", "test_plan_optimisation", "test_plan_model_sources", "test_design_self_critique",
    "test_design_critique_record", "test_latex_in_model_replies_nodes", "test_run_checks", "test_run_size_replay",
)


@pytest.fixture(autouse=True)
def _topic_reading_off_where_the_replies_are_scripted(request, monkeypatch):
    """At the plan step the engine reads what the topic asks for (one call) and looks for it in the plan (a few more).
    That stays on in every test except the ones listed in ``_SCRIPTED_AT_THE_PLAN_STEP``."""
    name = request.module.__name__.split(".")[-1]
    if name not in _SCRIPTED_AT_THE_PLAN_STEP and name not in _FIRST_REPLY_IS_THE_PLAN:
        return
    from core.engine import Engine

    async def off(self, state):  # noqa: ANN001
        return None

    if name in _SCRIPTED_AT_THE_PLAN_STEP:
        monkeypatch.setattr(Engine, "_cover_the_topic_in_the_plan", off)
    # The reading is also made before the plan is asked for (so the request can show the list): one more scripted reply.
    monkeypatch.setattr(Engine, "_read_topic_before_the_prompt", off)


@pytest.fixture(autouse=True)
def _no_crossref_retraction_lookup(request, monkeypatch):
    """The literature node looks every DOI up in Crossref for a retraction (core/retractions.py). Outside
    tests/test_retractions.py (which answers with httpx.MockTransport) the lookup answers "not checked" without a
    request, exactly as it would offline, so no engine test sends one."""
    if request.module.__name__.endswith(("test_retractions", "test_retractions_local_papers")):
        return
    import core.retractions as _ret

    async def offline(dois, **_kw):
        return {d: _ret._not_checked("the lookup is off in tests")
                for d in (_ret.normalize_doi(x) for x in dois) if d}

    async def offline_titles(wanted, transport=None):
        return {i: ("", "the lookup is off in tests") for i, _m, _c in wanted}

    monkeypatch.setattr(_ret, "check_dois", offline)
    if not request.module.__name__.endswith("test_named_works"):  # it answers with httpx.MockTransport too

        async def no_records(dois, fields, transport=None):
            return {}, "the lookup is off in tests"

        monkeypatch.setattr(_ret, "records_of", no_records)

        async def no_reference(doi, transport=None):
            return {}, "the lookup is off in tests"

        monkeypatch.setattr(_ret, "reference_of", no_reference)

        async def no_title(client, query, fields):
            return [], "the lookup is off in tests", True

        monkeypatch.setattr(_ret, "search_title", no_title)
    monkeypatch.setattr(_ret, "_dois_for_own_papers", offline_titles)



@pytest.fixture
def a_process_for_each_design(monkeypatch):
    """For tests that give FI made-up timings of a design: FI would measure the toy simulation's real time in a process
    that stays open (core/search_workers.py) and price the search by that instead."""
    monkeypatch.setattr("core.search_workers.can_share", lambda *_a: False)


@pytest.fixture(autouse=True)
def _no_embed_model_download(monkeypatch):
    """Keep the test suite hermetic: never let passage ranking download the
    sentence-transformer model (CI has no cache, and a download is slow +
    network-dependent). Force `_embed_model()` to return None so ranking
    stays on the deterministic lexical path unless a test injects its own
    (mocked) embedder. Real quests are unaffected — they load the model on
    first use."""
    import core.passages as _passages
    monkeypatch.setattr(_passages, "_EMBED_TRIED", True, raising=False)
    monkeypatch.setattr(_passages, "_EMBED_MODEL", None, raising=False)


@pytest.fixture(autouse=True)
def _isolate_skill_library(tmp_path_factory, monkeypatch):
    """No test may read the developer's real skill library.

    Skills live outside the repo, in ``FI_SKILLS_DIR`` (default
    ``~/.frontier-insight/skills``), because they are per-machine state
    rather than repository content. Nothing pointed the tests away from it,
    so every engine test discovered whatever happened to be installed —
    invisible while that was one skill, and decisive once it was 34: engine
    smoke tests began exercising real discovery, running each skill's
    self-test, and making a live selection call. Three of them failed on
    behaviour that had nothing to do with what they were testing, and the
    full sweep went from ~20 minutes to 1h55.

    A test that needs skills sets ``FI_SKILLS_DIR`` itself; the default is
    an empty directory so results depend on the repository, not the machine.
    """
    empty = tmp_path_factory.mktemp("fi_skills_empty")
    monkeypatch.setenv("FI_SKILLS_DIR", str(empty))
    # Skills other agents installed (~/.codex/skills, ~/.claude/skills, ...)
    # are read in place by default. Set-but-empty means none, so no test sees
    # the developer's own; a test that wants some sets this itself.
    monkeypatch.setenv("FI_EXTERNAL_SKILLS_DIRS", "")
    # The approval ledger lives outside the repo too, and an approval
    # recorded by a test must never reach the real one.
    monkeypatch.setenv(
        "FI_SKILLS_APPROVALS", str(empty.parent / "approvals.json"),
    )
    # So does the record of which skill contents passed their self-tests.
    # Per test, not shared: two tests building the same fake skill produce
    # the same content hash, and one test's recorded pass would answer the
    # other's self-test.
    monkeypatch.setenv(
        "FI_SKILLS_SELFTEST_CACHE",
        str(tmp_path_factory.mktemp("fi_selftest_cache") / "skill_selftest_cache.json"),
    )


@pytest.fixture(autouse=True)
def _isolate_profile(tmp_path_factory, monkeypatch):
    """No test may read or write the person's real profile (~/.frontier-insight/profile.json): a saved name there would
    change what a test is asked. Each test starts with none saved."""
    monkeypatch.setenv("FI_PROFILE_PATH", str(tmp_path_factory.mktemp("fi_profile") / "profile.json"))


@pytest.fixture(autouse=True)
def _isolate_fi_home(tmp_path_factory, monkeypatch):
    """No test may read or write the person's real ~/.frontier-insight/quests.json (core/quest_index.py): every quest a
    test starts would be listed there, and a real entry could answer a test's lookup. ``FI_HOME`` moves the whole
    per-person folder (core/fi_home.py); subprocesses a test starts inherit it."""
    monkeypatch.setenv("FI_HOME", str(tmp_path_factory.mktemp("fi_home")))


@pytest.fixture(autouse=True)
def _hermetic_arxiv_gate(tmp_path_factory, monkeypatch):
    """The arXiv queue keeps its pacing state and a 24-hour response cache
    under ``FI_CACHE_DIR`` (default ``~/.frontier-insight/cache``). No test may
    read or write the developer's real cache — a stale entry there would
    answer a later test's fake request — and no test should wait three
    seconds between fake arXiv requests. Tests of the queue itself restore
    the spacing and drive a fake clock."""
    monkeypatch.setenv("FI_CACHE_DIR", str(tmp_path_factory.mktemp("fi_cache")))
    from core import arxiv_gate

    monkeypatch.setattr(arxiv_gate, "MIN_INTERVAL_S", 0.0)
    arxiv_gate._PAUSED_QUESTS.clear()
    # A search source that says "too many requests" is asked again after a few seconds; no test waits for them.
    from core import knowledge

    monkeypatch.setattr(knowledge, "_rate_limit_sleep", lambda seconds: None)


@pytest.fixture(autouse=True)
def _hermetic_pandoc_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ``find_pandoc`` answerable by ``shutil.which`` alone in tests.

    ``generation/_pandoc.find_pandoc`` deliberately looks past PATH — into
    ``tools/pandoc[.exe]`` and then pypandoc's bundled binary — so a
    locked-down host can render paper.pdf with nothing but ``pip``. That is
    right for production and wrong for the suite: the many tests that
    simulate "no pandoc" by patching ``shutil.which`` would otherwise pass or
    fail based on whether ``pypandoc_binary`` happens to be installed on the
    machine running them, which is the same machine-dependence the
    ``FI_SKILLS_DIR`` fixture above exists to remove.

    Neutralising the pypandoc tier by default keeps ``shutil.which`` the
    single lever for those tests. Tests that specifically cover the new tiers
    call ``generation._pandoc`` helpers directly, so they are unaffected.
    """
    monkeypatch.setattr(
        "generation._pandoc._pypandoc_pandoc", lambda: None, raising=False,
    )


@pytest.fixture
def this_python(monkeypatch):
    """Run FI's checks of the generated code (``Engine._run_in_env``) with the interpreter running the tests, from the
    quest folder: no venv is made. For tests of the finding-by-finding repair, which run small test files."""
    import asyncio
    import shutil
    import subprocess

    from core.engine import Engine

    async def run(self, argv, *, timeout_s=180, env=None):
        for cache in (self.quest_root / "code").glob("**/__pycache__"):
            shutil.rmtree(cache, ignore_errors=True)

        def go():
            done = subprocess.run([sys.executable, "-B", *argv], cwd=self.quest_root, capture_output=True, text=True,
                                  timeout=timeout_s, env=env)
            return done.returncode, done.stdout, done.stderr

        return await asyncio.to_thread(go)

    monkeypatch.setattr(Engine, "_run_in_env", run)
