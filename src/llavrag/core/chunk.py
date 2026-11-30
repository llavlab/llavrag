"""Document -> chunks (own code): a document up to max_chars is one chunk; a longer one is cut at sentence ends into the
smallest number of chunks <= max_chars, balanced in length (hard cut inside a sentence only if one sentence is too long)."""
from __future__ import annotations

import math
import re

_SENT_END = re.compile(r"(?<=[.!?。！？;；])\s+|\n+")


def split_text(text: str, max_chars: int = 2048) -> list[str]:
    text = text or ""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    for s in _SENT_END.split(text):
        s = s.strip()
        while len(s) > max_chars:
            pieces.append(s[:max_chars])
            s = s[max_chars:]
        if s:
            pieces.append(s)
    n = math.ceil(len(text) / max_chars)
    target = len(text) / n
    chunks, cur = [], ""
    for s in pieces:
        if cur and (len(cur) + 1 + len(s) > max_chars or len(cur) >= target):
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        chunks.append(cur)
    return chunks
