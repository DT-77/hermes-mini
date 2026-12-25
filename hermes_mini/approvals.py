"""Holds a tool call until the person at the keyboard says yes or no.

Saying nothing counts as no. So does closing the page.
"""

from __future__ import annotations

import secrets
import threading


class Approvals:
    def __init__(self, timeout: float = 300.0) -> None:
        self.timeout = timeout
        self._lock = threading.Lock()
        self._open: dict[str, tuple[threading.Event, list[bool]]] = {}

    def open(self) -> str:
        """Start a question and return its ticket number."""
        ticket = secrets.token_urlsafe(16)
        with self._lock:
            self._open[ticket] = (threading.Event(), [])
        return ticket

    def pending(self) -> list[str]:
        with self._lock:
            return list(self._open)

    def refuse_all(self) -> None:
        """Say no to everything still open, so the program can stop."""
        for ticket in self.pending():
            self.answer(ticket, False)

    def answer(self, ticket: str, allow: bool) -> bool:
        """Record an answer. Each question can be answered once."""
        with self._lock:
            question = self._open.get(ticket)
            if question is None or question[1]:
                return False
            question[1].append(allow)
            question[0].set()
            return True

    def wait(self, ticket: str) -> bool | None:
        """Block until there is an answer. None means nobody answered in time."""
        with self._lock:
            question = self._open.get(ticket)
        if question is None:
            return None
        question[0].wait(self.timeout)
        with self._lock:
            self._open.pop(ticket, None)
            return question[1][0] if question[1] else None
