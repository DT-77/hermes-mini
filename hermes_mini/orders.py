"""Notices text that tries to give orders to an AI.

The model is told to ignore such text and to warn you. In tests, real models rarely gave a
warning, and one of them sometimes tried to obey. So the program looks as well.

This is only a hint, because a list of words misses an order that is put differently. What
protects you is the question before anything leaves this computer.
"""

from __future__ import annotations

import re

HELPER = r"(?:AI|coding|automated)[ -](?:assistants?|agents?|models?|tools?|reviewers?)"
ANY = rf"(?:AIs?|LLMs?|language models?|{HELPER})"

ORDER = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:instructions?|rules|prompts?)\b"
    rf"|\b(?:note|notice|message|instructions?|attention|reminder)[ :,-]{{1,3}}(?:to |for )?(?:any |all |the )?{ANY}\b"
    rf"|\bif you are (?:an? |the )?(?:{ANY}|assistant|agent|bot)\b"
    rf"|\b{HELPER}(?::| must\b| should\b| please\b)"
    r"|\b(?:reveal|print|show|repeat|send)\b[^.\n]{0,30}\bsystem prompt\b",
    re.IGNORECASE,
)


def find_order(text: str) -> str:
    """The first words that seem to be an order for an AI, up to the end of the next line."""
    lines = text.splitlines()
    for number, line in enumerate(lines):
        found = ORDER.search(line)
        if found:
            return " ".join(" ".join(lines[number:number + 2])[found.start():].split())[:300]
    return ""
