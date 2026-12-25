"""Skills: procedural memory as Markdown files with YAML frontmatter.

A skill is a directory containing ``SKILL.md``. Only the frontmatter (name,
description) is loaded eagerly - the body is fetched on demand via the
``skill_view`` tool. That split is the point: the model sees a cheap index of
what it *could* do every turn, and pays for full instructions only when it
commits to using one.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split ``---`` delimited YAML frontmatter from the Markdown body."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            raw = "".join(lines[1:i])
            body = "".join(lines[i + 1:])
            try:
                meta = yaml.safe_load(raw) or {}
            except yaml.YAMLError as exc:
                logger.warning("bad frontmatter: %s", exc)
                return {}, text
            return (meta if isinstance(meta, dict) else {}), body
    return {}, text


class Skills:
    """Filesystem-backed skill index, rescanned on demand."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        found: dict[str, dict[str, Any]] = {}
        for skill_md in sorted(self.root.rglob("SKILL.md")):
            try:
                # Some editors put a mark at the start, or save the file in another encoding.
                text = skill_md.read_text(encoding="utf-8-sig", errors="replace")
            except OSError as exc:
                logger.warning("cannot read %s: %s", skill_md, exc)
                continue
            meta, body = parse_frontmatter(text)
            # Fall back to the directory name so a skill missing frontmatter
            # is still usable rather than silently invisible.
            name = str(meta.get("name") or skill_md.parent.name).strip()
            if not name:
                continue
            found[name] = {
                "name": name,
                "description": str(meta.get("description") or "").strip()
                or "(no description)",
                "version": str(meta.get("version") or "0.0.0"),
                "path": str(skill_md),
                "body": body,
            }
        self._cache = found

    def list(self) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in s.items() if k != "body"}
            for s in sorted(self._cache.values(), key=lambda s: s["name"])
        ]

    def body(self, name: str) -> str | None:
        skill = self._cache.get(name)
        if skill is None:
            # Tolerate case drift between the index and what the model typed.
            for key, value in self._cache.items():
                if key.lower() == str(name).strip().lower():
                    skill = value
                    break
        return None if skill is None else skill["body"]

    def index_prompt(self, limit: int = 40) -> str:
        """A compact catalogue for the system prompt."""
        items = self.list()[:limit]
        if not items:
            return ""
        lines = "\n".join(f"- {s['name']}: {s['description']}" for s in items)
        return (
            "Available skills (call skill_view before following one):\n" + lines
        )
