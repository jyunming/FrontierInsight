"""The web pages a first-time person meets: Settings (provider states, the knowledge-base card) and the Launch of a
new quest (a no-cost check of the chosen model first). No model is called and nothing leaves this computer: the
status commands, the HTTP getter and Axon are replaced."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from core import provider_readiness as pr  # noqa: E402
from web.server import make_app  # noqa: E402

STATIC = Path(__file__).resolve().parent.parent / "web" / "static"


def _client(tmp_path: Path) -> TestClient:
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    return TestClient(make_app(output_root))


@pytest.fixture
def quiet_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pr, "_run_command", lambda argv, timeout_s: (None, ""))

    async def nothing(url, headers, timeout_s):  # noqa: ANN001, ANN202
        return None, None

    monkeypatch.setattr(pr, "_get_json", nothing)


# ---------------------------------------------------------------- Settings: providers


def test_availability_gives_a_state_and_a_sentence_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet_readiness: None,
) -> None:
    monkeypatch.setattr(pr.shutil, "which", lambda name: "/bin/claude" if name == "claude" else None)
    monkeypatch.setattr(pr, "_run_command", lambda argv, timeout_s: (0, '{"loggedIn": true}'))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    body = _client(tmp_path).get("/api/providers/availability").json()
    by = {p["name"]: p for p in body["providers"]}
    assert by["claude_cli"]["state"] == "signed_in" and by["claude_cli"]["available"] is True
    assert by["openai"]["state"] == "key_present"  # a key alone is never more than "key present"
    assert by["codex_cli"]["state"] == "not_installed" and by["codex_cli"]["available"] is False
    for p in body["providers"]:
        assert p["sentence"] and p["state_label"] and "READY" not in p["state_label"].upper()


def test_availability_for_one_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quiet_readiness: None) -> None:
    monkeypatch.setattr(pr.shutil, "which", lambda name: None)
    body = _client(tmp_path).get("/api/providers/availability?provider=ollama&model=llama3.2").json()
    assert [p["name"] for p in body["providers"]] == ["ollama"]
    assert body["providers"][0]["state"] == "not_installed"


def test_settings_page_shows_states_not_ready() -> None:
    html = (STATIC / "settings.html").read_text(encoding="utf-8")
    assert "'READY'" not in html and "SETUP REQUIRED" not in html
    assert "p.sentence" in html and "p.fix" in html


# ---------------------------------------------------------------- Settings: the knowledge base


class _FakeConfig:
    axon_store_base = "/store"
    bm25_path = "/store/bm25"
    api_key = "secret-value"


@pytest.fixture
def fake_axon(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    from core import knowledge as kmod

    events: dict[str, list[str]] = {"brain": [], "loop": []}

    class FakeBrain:
        def __init__(self, cfg) -> None:  # noqa: ANN001
            events["brain"].append("opened")
            try:
                asyncio.get_running_loop()
                events["loop"].append("on the event loop")
            except RuntimeError:
                events["loop"].append("in a worker thread")

        def switch_project(self, name: str) -> None:
            pass

        def list_documents(self):  # noqa: ANN202
            return [{"source": "fi_quest_paper", "chunks": 3}, {"source": "web-reingest", "chunks": 2}]

    monkeypatch.setattr(kmod, "_AXON_AVAILABLE", True)
    monkeypatch.setattr(kmod, "AxonBrain", FakeBrain, raising=False)
    monkeypatch.setattr(kmod, "AxonConfig", _FakeConfig, raising=False)
    return events


def test_settings_first_view_does_not_open_the_knowledge_base(
    tmp_path: Path, fake_axon: dict[str, list[str]],
) -> None:
    client = _client(tmp_path)
    started = time.monotonic()
    body = client.get("/api/knowledge/info").json()
    assert body["available"] is True and body["store_path"] == "/store"
    assert body["inventory"] == "on request"
    assert "total_chunks" not in body
    assert fake_axon["brain"] == []  # the store was not opened
    assert body["axon_config"]["api_key"].startswith("<redacted")
    assert time.monotonic() - started < 2.0


def test_inventory_runs_on_request_off_the_event_loop(tmp_path: Path, fake_axon: dict[str, list[str]]) -> None:
    body = _client(tmp_path).post("/api/knowledge/inventory").json()
    assert body["total_chunks"] == 5 and body["total_documents"] == 2
    assert fake_axon["brain"] == ["opened"]
    assert fake_axon["loop"] == ["in a worker thread"]


def test_inventory_has_a_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_axon: dict[str, list[str]],
) -> None:
    from core import knowledge as kmod
    import web.server as server

    class SlowBrain(kmod.AxonBrain):  # type: ignore[misc, name-defined]
        def list_documents(self):  # noqa: ANN202
            time.sleep(1.5)
            return []

    monkeypatch.setattr(kmod, "AxonBrain", SlowBrain)
    monkeypatch.setattr(server, "_KNOWLEDGE_INVENTORY_TIMEOUT_S", 0.2)
    body = _client(tmp_path).post("/api/knowledge/inventory").json()
    assert "did not answer within" in body["counts_error"]


def test_settings_page_counts_only_when_asked() -> None:
    html = (STATIC / "settings.html").read_text(encoding="utf-8")
    assert "Inspect knowledge base" in html
    first_view = html[html.index("async function loadAxonInfo"):html.index("async function inspectKnowledge")]
    assert "/api/knowledge/inventory" not in first_view
    assert "/api/knowledge/inventory" in html


# ---------------------------------------------------------------- Launch: the chosen model is checked first


def _answers() -> dict:
    return {
        "topic": "Web test topic", "title": "web-test", "output_kinds": ["paper_md"], "paper_format": "generic",
        "no_simulation": False, "study_depth": "journal-length", "comparative_baseline": "b", "success_metric": "m",
        "budget": "5 minutes", "clarify_mode": "auto", "review_panel": [], "knowledge_enabled": False,
        "provider": "openai", "provider_model": "gpt-5",
    }


# ---------------------------------------------------------------- text drift




def test_reingest_uses_the_running_service_without_the_axon_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The service mode needs the running service, not the axon package in FI's environment: re-ingest goes through the
    knowledge layer, which uses the service, and only a knowledge layer that is not there stops it."""
    from core import knowledge as kmod

    written: list[str] = []

    class Brain:
        def ingest(self, documents):  # noqa: ANN001, ANN202
            written.extend(d["metadata"]["quest_id"] for d in documents)
            return len(documents)

        def finalize_ingest(self) -> None:
            pass

    monkeypatch.setattr(kmod, "_AXON_AVAILABLE", False)
    monkeypatch.setattr(kmod, "_AXON_IMPORT_ERROR", ImportError("No module named 'axon'"), raising=False)
    monkeypatch.setattr(kmod.Knowledge, "_build_brain", staticmethod(lambda cfg: Brain()))
    monkeypatch.setattr(kmod.Knowledge, "_seed_source_catalog", lambda self: None)
    (tmp_path / "outputs" / "q1" / "paper").mkdir(parents=True)
    (tmp_path / "outputs" / "q1" / "paper" / "paper.md").write_text("# A paper\n\nText.\n", encoding="utf-8")
    body = TestClient(make_app(tmp_path / "outputs")).post("/api/knowledge/reingest").json()
    assert body["ingested"] == 1 and written == ["q1"]
