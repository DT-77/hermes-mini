"""Turns a web page into the text a person would read on it.

Most of a page is code. An encyclopedia article can be half a million characters long, and
only a fraction of that is text. A model has no room for the rest.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

OWN_LINE = {"article", "blockquote", "br", "dd", "div", "dt", "figcaption", "footer", "form", "h1", "h2", "h3", "h4",
            "h5", "h6", "header", "hr", "li", "main", "nav", "option", "p", "pre", "section", "table", "title", "tr"}


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self.inside = ""  # script, style or pre

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "pre"}:
            self.inside = tag
        self._gap(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == self.inside:
            self.inside = ""
        self._gap(tag)

    def handle_data(self, data: str) -> None:
        if self.inside == "pre":
            self.text.append(data)  # a code sample, where every line counts
        elif not self.inside:
            self.text.append(data.replace("\n", " "))

    def _gap(self, tag: str) -> None:
        """Keeps the words of two paragraphs or two table cells apart."""
        if tag in OWN_LINE:
            self.text.append("\n")
        elif tag in {"td", "th"}:
            self.text.append(" ")


def readable(html: str) -> str:
    reader = _Reader()
    reader.feed(html)
    reader.close()
    text = re.sub(r"[^\S\n]+", " ", "".join(reader.text))
    return re.sub(r" ?\n\s*", "\n", text).strip()
