"""Shared helpers. The model is a stand-in that replays a script, so no test needs the internet."""

from __future__ import annotations

import contextlib
import json
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from hermes_mini.config import Config
from hermes_mini.server import create_app
from hermes_mini.skills import Skills
from hermes_mini.store import Store
from hermes_mini.tools import build_registry


def tool_call(name: str, args: dict | str, cid: str = "c1"):
    arguments = args if isinstance(args, str) else json.dumps(args)
    return SimpleNamespace(id=cid, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def reply(content: str = "", *calls, finish: str = "stop", tokens: int | None = None):
    """What a model's server sends back. tokens is how much of the chat it says it has seen."""
    message = SimpleNamespace(content=content, tool_calls=list(calls))
    usage = SimpleNamespace(prompt_tokens=tokens) if tokens else None
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage)


class StandIn:
    """Replays replies in order and remembers what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        return self.replies.pop(0) if self.replies else reply("done")


def play(app, *replies) -> StandIn:
    stand_in = StandIn(replies)
    app.state.agent.client = SimpleNamespace(chat=SimpleNamespace(completions=stand_in))
    return stand_in


def chat(client, text: str, session_id: str | None = None) -> list[dict]:
    response = client.post("/api/chat", json={"message": text, "session_id": session_id})
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


@contextlib.contextmanager
def answering(app, allow: bool):
    """Plays the person who clicks the button. Yields the number of questions answered."""
    stop, count = threading.Event(), []

    def person():
        while not stop.wait(0.01):
            for ticket in app.state.agent.approvals.pending():
                if app.state.agent.approvals.answer(ticket, allow):
                    count.append(ticket)

    thread = threading.Thread(target=person, daemon=True)
    thread.start()
    try:
        yield count
    finally:
        stop.set()
        thread.join()


@pytest.fixture()
def cfg(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return Config(home=tmp_path / "home", workspace=workspace, approval_timeout=5)


@pytest.fixture()
def store(tmp_path):
    s = Store(tmp_path / "state.db")
    yield s
    s.close()


@pytest.fixture()
def tools(cfg, store, tmp_path):
    return build_registry(cfg, store, Skills(tmp_path / "skills"))


@pytest.fixture()
def app(cfg):
    return create_app(cfg)


@pytest.fixture()
def client(app):
    with TestClient(app, base_url="http://127.0.0.1:8808") as c:
        yield c
