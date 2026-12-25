"""SQLite persistence: sessions, messages, memories, and full-text recall.

Two FTS5 indexes back the agent's two kinds of recall:

* ``messages_fts`` - search across every past conversation, which is what
  makes a session from last week reachable from this one.
* ``memories_fts`` - search the durable facts the agent chose to keep.

Both are external-content tables kept in sync by triggers, so the index can
never drift from the rows it describes.
"""

from __future__ import annotations

import functools
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL DEFAULT 'New chat',
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL DEFAULT '',
    tool_calls   TEXT,
    tool_call_id TEXT,
    name         TEXT,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    key        TEXT UNIQUE,
    text       TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'fact',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts
    USING fts5(content, content='messages', content_rowid='id', tokenize='porter');

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content)
        VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content)
        VALUES ('delete', old.id, old.content);
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
    USING fts5(text, content='memories', content_rowid='id', tokenize='porter');

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
"""


def _fts_query(raw: str) -> str:
    """Quote user text into a literal FTS5 phrase query.

    FTS5 treats ``*``, ``:``, ``-``, ``(``  and ``"`` as syntax, so raw user
    input reaches the parser as an operator and raises OperationalError. Each
    token is emitted as a quoted phrase instead, which searches for the words
    themselves rather than failing on punctuation.
    """
    tokens = [t for t in "".join(c if c.isalnum() else " " for c in raw).split() if t]
    if not tokens:
        return '""'
    return " ".join(f'"{t}"' for t in tokens)


def _one_at_a_time(method):
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return run


class Store:
    """The database. The web server uses several threads, so calls take turns."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    @_one_at_a_time
    def close(self) -> None:
        self.db.close()

    # ---- sessions -------------------------------------------------------

    @_one_at_a_time
    def create_session(self, title: str = "New chat") -> str:
        sid = uuid.uuid4().hex
        now = time.time()
        self.db.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?,?,?,?)",
            (sid, title, now, now),
        )
        self.db.commit()
        return sid

    @_one_at_a_time
    def ensure_session(self, session_id: str | None) -> str:
        if not session_id:
            return self.create_session()
        row = self.db.execute(
            "SELECT id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return row["id"] if row else self.create_session()

    @_one_at_a_time
    def has_session(self, session_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone() is not None

    @_one_at_a_time
    def list_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.db.execute(
            """
            SELECT s.id, s.title, s.created_at, s.updated_at,
                   (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
            FROM sessions s ORDER BY s.updated_at DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    @_one_at_a_time
    def rename_session(self, session_id: str, title: str) -> None:
        self.db.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
            (title[:120], time.time(), session_id),
        )
        self.db.commit()

    @_one_at_a_time
    def delete_session(self, session_id: str) -> None:
        self.db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self.db.commit()

    # ---- messages -------------------------------------------------------

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str = "",
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
        name: str | None = None,
    ) -> int:
        now = time.time()
        cur = self.db.execute(
            """INSERT INTO messages
               (session_id, role, content, tool_calls, tool_call_id, name, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (
                session_id,
                role,
                content or "",
                json.dumps(tool_calls) if tool_calls else None,
                tool_call_id,
                name,
                now,
            ),
        )
        self.db.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
        )
        self.db.commit()
        return int(cur.lastrowid)

    @_one_at_a_time
    def history(self, session_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """Return messages in wire format, oldest first."""
        rows = self.db.execute(
            """SELECT * FROM (
                   SELECT * FROM messages WHERE session_id = ?
                   ORDER BY id DESC LIMIT ?
               ) ORDER BY id ASC""",
            (session_id, limit),
        ).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            msg: dict[str, Any] = {"role": r["role"], "content": r["content"]}
            if r["tool_calls"]:
                msg["tool_calls"] = json.loads(r["tool_calls"])
                # The wire format requires content to be null, not "", when
                # the assistant turn is purely tool calls.
                msg["content"] = r["content"] or None
            if r["tool_call_id"]:
                msg["tool_call_id"] = r["tool_call_id"]
            if r["name"]:
                msg["name"] = r["name"]
            out.append(msg)
        return out

    @_one_at_a_time
    def search_messages(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.execute(
            """
            SELECT m.session_id, s.title, m.role, m.created_at,
                   snippet(messages_fts, 0, '[', ']', ' ... ', 24) AS snippet
            FROM messages_fts
            JOIN messages m ON m.id = messages_fts.rowid
            JOIN sessions s ON s.id = m.session_id
            WHERE messages_fts MATCH ?
            ORDER BY bm25(messages_fts) LIMIT ?
            """,
            (_fts_query(query), limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---- memories -------------------------------------------------------

    @_one_at_a_time
    def write_memory(self, text: str, key: str | None = None, kind: str = "fact") -> int:
        now = time.time()
        if key:
            # Re-writing a keyed memory updates it in place: the agent should
            # be able to correct a fact without accumulating contradictions.
            row = self.db.execute(
                """INSERT INTO memories (key, text, kind, created_at, updated_at)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(key) DO UPDATE SET
                       text = excluded.text, kind = excluded.kind, updated_at = excluded.updated_at
                   RETURNING id""",
                (key, text, kind, now, now),
            ).fetchone()
            self.db.commit()
            return int(row["id"])
        cur = self.db.execute(
            "INSERT INTO memories (key, text, kind, created_at, updated_at) VALUES (NULL,?,?,?,?)",
            (text, kind, now, now),
        )
        self.db.commit()
        return int(cur.lastrowid)

    @_one_at_a_time
    def memory_with_key(self, key: str) -> str | None:
        row = self.db.execute("SELECT text FROM memories WHERE key = ?", (key,)).fetchone()
        return row["text"] if row else None

    @_one_at_a_time
    def search_memories(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        rows = self.db.execute(
            """
            SELECT m.id, m.key, m.text, m.kind, m.updated_at
            FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ? ORDER BY bm25(memories_fts) LIMIT ?
            """,
            (_fts_query(query), limit),
        ).fetchall()
        return [dict(r) for r in rows]

    @_one_at_a_time
    def recent_memories(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT id, key, text, kind, updated_at FROM memories ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    @_one_at_a_time
    def delete_memory(self, memory_id: int) -> None:
        self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.db.commit()

    @_one_at_a_time
    def stats(self) -> dict[str, int]:
        def count(table: str) -> int:
            return int(self.db.execute(f"SELECT COUNT(*) c FROM {table}").fetchone()["c"])

        return {
            "sessions": count("sessions"),
            "messages": count("messages"),
            "memories": count("memories"),
        }
