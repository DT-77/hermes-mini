"""Other websites must not be able to use the server, and the page must stay locked down."""

import re
from pathlib import Path

import pytest

import hermes_mini

UI = Path(hermes_mini.__file__).parent / "ui"


@pytest.mark.parametrize("headers", [
    {"Host": "evil.example"},                                     # a name that points at 127.0.0.1
    {"Host": "evil.example:8808"},
    {"Host": "127.0.0.1.evil.example"},
    {"Host": "["},
    {"Origin": "https://evil.example"},
    {"Origin": "null"},
    {"Origin": "http://127.0.0.1:3000"},                          # another program on this computer
    {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"},
])
def test_requests_from_elsewhere_are_refused(client, headers):
    for method, path in (("GET", "/"), ("GET", "/api/sessions"), ("POST", "/api/chat"), ("DELETE", "/api/memories/1")):
        assert client.request(method, path, headers=headers).status_code == 403


def test_the_page_itself_is_welcome(client):
    own = {"Origin": "http://127.0.0.1:8808", "Sec-Fetch-Site": "same-origin"}
    assert client.get("/api/health", headers=own).status_code == 200
    assert client.get("/", headers={"Host": "localhost:8808", "Sec-Fetch-Site": "none"}).status_code == 200


def test_every_answer_carries_the_safety_headers(client):
    for path in ("/", "/app.js", "/style.css", "/api/health", "/nope"):
        headers = client.get(path).headers
        assert "default-src 'none'" in headers["content-security-policy"]
        assert "unsafe" not in headers["content-security-policy"]
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["cross-origin-resource-policy"] == "same-origin"
    assert "content-security-policy" in client.get("/", headers={"Host": "evil.example"}).headers


def test_there_are_no_automatic_api_pages(client):
    assert [client.get(p).status_code for p in ("/docs", "/redoc", "/openapi.json")] == [404] * 3


def test_the_page_never_builds_html_from_text():
    script = (UI / "app.js").read_text(encoding="utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|new Function", script)
    page = (UI / "index.html").read_text(encoding="utf-8")
    assert "<style" not in page and " style=" not in page and not re.search(r"<script(?![^>]*src=)", page) and not re.search(r"\son\w+=", page)
    assert not re.search(r"https?://(?!www\.w3\.org)", page + script + (UI / "style.css").read_text(encoding="utf-8"))


def test_the_page_knows_every_tool(client):
    script = (UI / "app.js").read_text(encoding="utf-8")
    for name in (*client.get("/api/health").json()["tools"], "run_shell"):
        assert f"  {name}: {{" in script


def test_facts_and_chats_can_be_deleted(app, client):
    fact = app.state.store.write_memory("ships on Fridays", key="cadence")
    assert client.get("/api/search", params={"q": "fridays"}).json()["memories"]
    client.delete(f"/api/memories/{fact}")
    assert client.get("/api/memories").json() == []
    sid = app.state.store.create_session("old")
    client.delete(f"/api/sessions/{sid}")
    assert client.get("/api/sessions").json() == []
