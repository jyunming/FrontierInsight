"""A page of another site cannot act on this machine through ``fi --serve`` (web/same_origin.py).

The failing input: such a page sent POST /api/quests/start as plain text, which a browser sends without asking the server
first, and it was accepted: a study started, calling the service and reading the key variable that page had named."""
from __future__ import annotations

import socket
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from web.same_origin import own_names  # noqa: E402
from web.server import make_app  # noqa: E402

HERE = "http://127.0.0.1:8765"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from web.quest_launcher import QuestLauncher

    started: list[object] = []

    monkeypatch.setattr(QuestLauncher, "launch", lambda self, **kwargs: started.append(kwargs))
    app = make_app(tmp_path, host="127.0.0.1")
    found = TestClient(app, base_url=HERE, raise_server_exceptions=False)
    found.started = started  # type: ignore[attr-defined]
    return found


@pytest.mark.parametrize("origin", ["http://evil.example", "http://127.0.0.1:9999", "https://127.0.0.1:8765.evil.example", "null"])
def test_a_page_of_another_site_can_start_nothing(client, origin: str) -> None:
    body = '{"topic": "x", "provider": {"base_url": "http://evil.example/v1", "api_key_env": "SECRET"}}'
    got = client.post("/api/quests/start", content=body, headers={"Origin": origin, "Content-Type": "text/plain"})
    assert got.status_code == 403 and "another site" in got.json()["detail"], got.text
    assert client.started == []


@pytest.mark.parametrize("method, path", [("post", "/api/quests/a/resume"), ("delete", "/api/quests/a"), ("put", "/api/quests/a/plan"),
                                          ("post", "/api/skills/mine/remove"), ("post", "/api/system/install-tectonic")])
def test_no_route_that_changes_something_takes_it(client, method: str, path: str) -> None:
    assert getattr(client, method)(path, headers={"Origin": "http://evil.example"}).status_code == 403


def test_a_name_pointed_at_this_machine_is_refused_for_reading_too(client) -> None:
    got = client.get("/api/quests", headers={"Host": "evil.example:8765"})
    assert got.status_code == 403 and "address it printed" in got.json()["detail"], got.text


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765", "[::1]:8765", "192.168.1.20:8765", f"{socket.gethostname()}:8765"])
def test_fis_own_page_and_a_program_go_on_working(client, host: str) -> None:
    assert client.get("/api/quests", headers={"Host": host}).status_code == 200
    own = client.delete("/api/quests/nothing", headers={"Host": host, "Origin": f"http://{host}"})
    program = client.delete("/api/quests/nothing", headers={"Host": host})
    assert own.status_code == program.status_code != 403, (own.text, program.text)


def test_the_name_the_server_was_started_with_is_its_own() -> None:
    assert "lab.example" in own_names("lab.example") and "::1" in own_names("[::1]")
