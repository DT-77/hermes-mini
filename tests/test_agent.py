import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from hermes_mini.server import create_app

from .conftest import answering, chat, play, reply, tool_call


def kinds(events):
    return [e["type"] for e in events]


def one(events, kind):
    return next(e for e in events if e["type"] == kind)


def test_a_plain_answer(app, client):
    play(app, reply("Athens."))
    events = chat(client, "capital of Greece?")
    assert kinds(events) == ["session", "final", "done"]
    sid = one(events, "session")["session_id"]
    assert [m["role"] for m in client.get(f"/api/sessions/{sid}").json()["messages"]] == ["user", "assistant"]
    assert client.get("/api/sessions").json()[0]["title"] == "capital of Greece?"


def test_a_tool_result_goes_back_to_the_model(app, client, cfg):
    (cfg.workspace / "hello.txt").write_text("the word is capybara")
    model = play(app, reply("", tool_call("read_file", {"path": "hello.txt"})), reply("It says capybara."))
    events = chat(client, "read hello.txt")
    assert kinds(events) == ["session", "tool_call", "tool_result", "final", "done"]
    assert any(m["role"] == "tool" and "capybara" in m["content"] for m in model.requests[1]["messages"])


# ---- asking first --------------------------------------------------------

WRITE = ("write_file", {"path": "new.txt", "content": "hi"})


def test_nothing_is_written_before_you_allow_it(app, client, cfg):
    play(app, reply("", tool_call(*WRITE)), reply("Saved."))
    with answering(app, True) as answered:
        events = chat(client, "save it")
    assert kinds(events) == ["session", "tool_call", "approval", "approval_done", "tool_result", "final", "done"]
    question = one(events, "approval")
    assert (question["name"], question["arguments"]) == WRITE
    assert question["note"] == "This makes a new file, new.txt."
    assert len(answered) == 1 and (cfg.workspace / "new.txt").read_text() == "hi"


def test_no_means_no(app, client, cfg):
    model = play(app, reply("", tool_call(*WRITE)), reply("Understood."))
    with answering(app, False):
        events = chat(client, "save it")
    assert one(events, "approval_done")["allowed"] is False
    assert not (cfg.workspace / "new.txt").exists()
    assert "the user said no" in model.requests[1]["messages"][-1]["content"]


def test_silence_means_no(cfg):
    app = create_app(replace(cfg, approval_timeout=0.2))
    play(app, reply("", tool_call(*WRITE)), reply("Understood."))
    with TestClient(app, base_url="http://127.0.0.1:8808") as client:
        events = chat(client, "save it")
    assert one(events, "approval_done")["allowed"] is None
    assert not (cfg.workspace / "new.txt").exists()


def test_you_are_not_asked_about_a_call_that_cannot_work(app, client):
    play(app, reply("", tool_call("write_file", {"path": "../out.txt", "content": "x"})), reply("I could not."))
    events = chat(client, "write outside")
    assert "approval" not in kinds(events)
    assert "outside the workspace" in one(events, "tool_result")["result"]


def test_looking_does_not_ask(app, client):
    play(app, reply("", tool_call("list_dir", {})), reply("Empty."))
    assert "approval" not in kinds(chat(client, "what is there?"))


def test_every_call_gets_its_own_question(app, client):
    play(app, reply("", tool_call("write_file", {"path": "a.txt", "content": "1"}, "c1"),
                    tool_call("write_file", {"path": "b.txt", "content": "2"}, "c2")), reply("Both saved."))
    with answering(app, True) as answered:
        chat(client, "save both")
    assert len(set(answered)) == 2


def test_an_answer_counts_once(app, client):
    ticket = app.state.agent.approvals.open()
    assert client.post(f"/api/approvals/{ticket}", json={"allow": "yes"}).status_code == 422
    assert client.post(f"/api/approvals/{ticket}", json={"allow": False}).status_code == 200
    assert client.post(f"/api/approvals/{ticket}", json={"allow": True}).status_code == 404
    assert client.post("/api/approvals/made-up", json={"allow": True}).status_code == 404
    assert app.state.agent.approvals.wait(ticket) is False


# ---- when the model misbehaves -------------------------------------------

def test_a_model_that_never_stops_is_stopped(cfg):
    app = create_app(replace(cfg, max_tool_rounds=3))
    play(app, *[reply("", tool_call("list_dir", {}, f"c{i}")) for i in range(10)])
    with TestClient(app, base_url="http://127.0.0.1:8808") as client:
        events = chat(client, "spin")
    assert kinds(events).count("tool_call") == 3
    assert "3 rounds" in one(events, "error")["message"]


def test_arguments_that_are_not_json(app, client):
    play(app, reply("", tool_call("write_file", "{broken")), reply("Sorry."))
    events = chat(client, "go")
    assert "approval" not in kinds(events) and "not valid JSON" in one(events, "tool_result")["result"]


def test_an_empty_reply_gets_one_more_try_without_tools(app, client):
    model = play(app, reply(""), reply("Here is the answer."))
    events = chat(client, "go")
    assert one(events, "final")["content"] == "Here is the answer."
    assert "tools" in model.requests[0] and "tools" not in model.requests[1]
    sid = one(events, "session")["session_id"]
    assert [m["role"] for m in client.get(f"/api/sessions/{sid}").json()["messages"]] == ["user", "assistant"]


def test_two_empty_replies_are_an_error(app, client):
    play(app, reply(""), reply("  "))
    events = chat(client, "go")
    assert "empty reply twice" in one(events, "error")["message"] and "final" not in kinds(events)


def test_a_model_that_cannot_be_reached(app, client):
    model = play(app)
    model.create = lambda **_: (_ for _ in ()).throw(RuntimeError("connection refused"))
    assert "connection refused" in one(chat(client, "hi"), "error")["message"]


def test_a_chat_that_was_cut_off_can_go_on(app, client):
    """Closing the page halfway leaves a tool call without a result. Models refuse such a chat."""
    store = app.state.store
    sid = store.create_session("cut off")
    store.add_message(sid, "user", "save it")
    store.add_message(sid, "assistant", "", tool_calls=[
        {"id": "c9", "type": "function", "function": {"name": "write_file", "arguments": json.dumps(WRITE[1])}}])
    model = play(app, reply("Shall I try again?"))
    chat(client, "hello?", sid)
    sent = model.requests[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "user"]
    assert sent[3]["tool_call_id"] == "c9" and "interrupted" in sent[3]["content"]
    shown = client.get(f"/api/sessions/{sid}").json()["messages"]
    assert [m["role"] for m in shown] == ["user", "assistant", "tool", "user", "assistant"]


def test_kept_facts_reach_later_chats(app, client):
    app.state.store.write_memory("ships on Fridays", key="cadence")
    model = play(app, reply("ok"))
    chat(client, "hi")
    assert "ships on Fridays" in model.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize("path", ["/api/sessions/nope", "/api/skills/nope"])
def test_missing_things_are_404(client, path):
    assert client.get(path).status_code == 404
