"""Runs the real program on a real port, with a stand-in for the model's server."""

import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import uvicorn

from hermes_mini import demo
from hermes_mini.server import create_app


class ModelServer(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, self.headers["Authorization"], request))
        message = {"role": "assistant", "content": None, **self.server.replies.pop(0)}
        body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": request["model"], "choices": [
            {"index": 0, "finish_reason": "stop", "message": message}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def model():
    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelServer)
    server.seen, server.replies = [], []
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


class Program:
    def __init__(self, app):
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error",
                                                    timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        while not self.server.started:
            time.sleep(0.01)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20)

    def events(self, response):
        for line in response.iter_lines():
            if line.startswith("data: "):
                yield json.loads(line[6:])

    def ask(self, text, session_id=None):
        return self.http.stream("POST", "/api/chat", json={"message": text, "session_id": session_id})

    def stop(self):
        self.server.should_exit = True
        self.thread.join(10)
        return not self.thread.is_alive()


@pytest.fixture()
def run():
    programs = []

    def start(app):
        programs.append(Program(app))
        return programs[-1]

    yield start
    for program in programs:
        program.http.close()
        program.stop()


def wants(name, args):
    return {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_the_whole_way_through(cfg, model, run):
    model.replies = [wants("write_file", {"path": "a.txt", "content": "hi"}), {"content": "Saved."}]
    program = run(create_app(replace(cfg, base_url=f"http://127.0.0.1:{model.server_port}/v1", api_key="test-value")))
    seen = []
    with program.ask("save hi in a.txt") as response:
        for event in program.events(response):
            seen.append(event["type"])
            if event["type"] == "approval":
                assert not (cfg.workspace / "a.txt").exists()  # the question arrives first, live
                assert program.http.post(f"/api/approvals/{event['id']}", json={"allow": True}).json() == {"allowed": True}
            if event["type"] == "final":
                assert event["content"] == "Saved."
    assert seen == ["session", "tool_call", "approval", "approval_done", "tool_result", "final", "done"]
    assert (cfg.workspace / "a.txt").read_text() == "hi"
    path, key, request = model.seen[1]
    assert (path, key) == ("/v1/chat/completions", "Bearer test-value")
    assert request["messages"][-1] == {"role": "tool", "content": "wrote 2 characters to a.txt", "tool_call_id": "c1", "name": "write_file"}


def test_closing_the_page_means_no(cfg, model, run):
    model.replies = [wants("write_file", {"path": "a.txt", "content": "hi"}), {"content": "Hello again."}]
    app = create_app(replace(cfg, base_url=f"http://127.0.0.1:{model.server_port}/v1"))
    program = run(app)
    with program.ask("save hi in a.txt") as response:
        for event in program.events(response):
            if event["type"] == "session":
                session_id = event["session_id"]
            if event["type"] == "approval":
                ticket = event["id"]
                break
    time.sleep(0.3)
    program.http.post(f"/api/approvals/{ticket}", json={"allow": True})  # too late
    time.sleep(0.3)
    assert not (cfg.workspace / "a.txt").exists()
    with program.ask("hello?", session_id) as response:
        assert any(e["type"] == "final" and e["content"] == "Hello again." for e in program.events(response))


def test_it_can_be_stopped_while_a_question_is_open(cfg, model, run):
    model.replies = [wants("write_file", {"path": "a.txt", "content": "hi"})]
    program = run(create_app(replace(cfg, approval_timeout=60, base_url=f"http://127.0.0.1:{model.server_port}/v1")))
    with program.ask("save hi in a.txt") as response:
        for event in program.events(response):
            if event["type"] == "approval":
                started = time.monotonic()
                assert program.stop()
                assert time.monotonic() - started < 8
                break
    assert not (cfg.workspace / "a.txt").exists()


@pytest.mark.parametrize("allow", [True, False])
def test_the_demo(tmp_path, run, allow):
    cfg = demo.config(tmp_path)
    app = create_app(cfg, hint=demo.HINT)
    app.state.agent.client = demo.Script()
    program = run(app)
    asked = []
    with program.ask(demo.HINT) as response:
        for event in program.events(response):
            if event["type"] == "approval":
                asked.append(event["name"])
                program.http.post(f"/api/approvals/{event['id']}", json={"allow": allow and event["name"] == "write_file"})
            if event["type"] == "final":
                answer = event["content"]
    assert asked == ["http_get", "write_file"]
    assert 'Your "no" kept them here' in answer
    assert (cfg.workspace / "summary.md").exists() is allow
