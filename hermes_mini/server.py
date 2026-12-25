"""The web page and its API.

There is no login, so the server only listens on this computer. That is not enough on its
own: any website you visit could try to send requests to 127.0.0.1 through your browser.
The Guard below turns those away.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, StrictBool

from . import __version__, demo
from .agent import Agent, close_open_calls, sse
from .config import Config
from .skills import Skills
from .store import Store

logger = logging.getLogger(__name__)
UI = Path(__file__).parent / "ui"

LOCAL_NAMES = {"127.0.0.1", "localhost"}
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
        "require-trusted-types-for 'script'; trusted-types 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}


class Guard:
    """Only answers requests that come from this program's own page."""

    def __init__(self, app: Any) -> None:
        self.app = app

    @staticmethod
    def problem(headers: dict[str, str]) -> str | None:
        host = headers.get("host", "")
        try:
            name = urlsplit(f"//{host}").hostname
        except ValueError:
            name = None
        # A hostile website can point its own name at 127.0.0.1, but the browser still
        # sends that name here.
        if name not in LOCAL_NAMES:
            return "this server only answers to 127.0.0.1 and localhost"
        origin = headers.get("origin")
        if origin is not None and origin != f"http://{host}":
            return "requests from other websites are not allowed"
        if headers.get("sec-fetch-site", "none") not in {"none", "same-origin"}:
            return "requests from other websites are not allowed"
        return None

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            if scope["type"] == "lifespan":
                await self.app(scope, receive, send)
            return

        async def send_with_headers(message: dict) -> None:
            if message["type"] == "http.response.start":
                extra = [(k.lower().encode(), v.encode()) for k, v in HEADERS.items()]
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        problem = self.problem({k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]})
        if problem:
            body = json.dumps({"detail": problem}).encode()
            await send_with_headers({"type": "http.response.start", "status": 403,
                                     "headers": [(b"content-type", b"application/json"),
                                                 (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send_with_headers)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=100_000)
    session_id: str | None = None


class Answer(BaseModel):
    allow: StrictBool


def create_app(cfg: Config | None = None, hint: str = "") -> FastAPI:
    cfg = cfg or Config.from_env()
    store = Store(cfg.db_path)
    skills = Skills(cfg.skills_dir)
    agent = Agent(cfg, store, skills)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        agent.approvals.refuse_all()

    # The automatic API pages load scripts from another website, so they are off.
    app = FastAPI(title="Hermes Mini", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(Guard)
    app.state.cfg = cfg
    app.state.store = store
    app.state.agent = agent

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "model": cfg.model,
            "tools": agent.registry.names(),
            "asks": [n for n in agent.registry.names() if agent.registry.asks(n)],
            "skills": len(skills.list()),
            "stats": store.stats(),
            "hint": hint,
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> StreamingResponse:
        session_id = store.ensure_session(req.session_id)

        def stream():
            yield sse({"type": "session", "session_id": session_id})
            try:
                for event in agent.run(session_id, req.message):
                    yield sse(event)
            except Exception as exc:  # the page must still hear that the turn is over
                logger.exception("chat failed")
                yield sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            yield sse({"type": "done"})

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/api/approvals/{ticket}")
    def approve(ticket: str, answer: Answer) -> dict[str, bool]:
        if not agent.approvals.answer(ticket, answer.allow):
            raise HTTPException(status_code=404, detail="this question is no longer open")
        return {"allowed": answer.allow}

    @app.get("/api/sessions")
    def sessions() -> list[dict[str, Any]]:
        return store.list_sessions()

    @app.get("/api/sessions/{session_id}")
    def session_detail(session_id: str) -> dict[str, Any]:
        if not store.has_session(session_id):
            raise HTTPException(status_code=404, detail="no such chat")
        return {"session_id": session_id, "messages": close_open_calls(store.history(session_id, limit=500))}

    @app.delete("/api/sessions/{session_id}")
    def session_delete(session_id: str) -> dict[str, bool]:
        store.delete_session(session_id)
        return {"deleted": True}

    @app.get("/api/search")
    def search(q: str) -> dict[str, Any]:
        return {"messages": store.search_messages(q), "memories": store.search_memories(q)}

    @app.get("/api/memories")
    def memories() -> list[dict[str, Any]]:
        return store.recent_memories(limit=200)

    @app.delete("/api/memories/{memory_id}")
    def memory_delete(memory_id: int) -> dict[str, bool]:
        store.delete_memory(memory_id)
        return {"deleted": True}

    @app.get("/api/skills")
    def skills_list() -> list[dict[str, Any]]:
        skills.reload()
        return skills.list()

    @app.get("/api/skills/{name}")
    def skill_detail(name: str) -> dict[str, Any]:
        body = skills.body(name)
        if body is None:
            raise HTTPException(status_code=404, detail="no such skill")
        return {"name": name, "body": body}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(UI / "index.html", media_type="text/html")

    @app.get("/app.js")
    def script() -> FileResponse:
        return FileResponse(UI / "app.js", media_type="text/javascript")

    @app.get("/style.css")
    def style() -> FileResponse:
        return FileResponse(UI / "style.css", media_type="text/css")

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes-mini", description="Start Hermes Mini on this computer.")
    parser.add_argument("--port", type=int, default=8808)
    parser.add_argument("--demo", action="store_true", help="try the page without an AI model")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import uvicorn

    with tempfile.TemporaryDirectory(prefix="hermes-mini-", ignore_cleanup_errors=True) as folder:
        try:
            cfg = demo.config(Path(folder)) if args.demo else Config.from_env()
        except ValueError as exc:
            parser.error(str(exc))
        app = create_app(cfg, hint=demo.HINT if args.demo else "")
        if args.demo:
            app.state.agent.client = demo.Script()
        print(f"\n  Hermes Mini is at http://127.0.0.1:{args.port}\n"
              f"  Model: {cfg.model}{'' if args.demo else f' at {cfg.base_url}'}\n"
              f"  It can only touch files in {cfg.workspace}\n")
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", timeout_graceful_shutdown=2)
        app.state.store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
