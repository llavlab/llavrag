"""Append-only JSONL caches for judge answers and dense results (thread-safe); keys are sha1 hex digests."""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path


def key(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update((p if isinstance(p, str) else json.dumps(p, sort_keys=True, ensure_ascii=False)).encode())
        h.update(b"\x00")
    return h.hexdigest()


class JsonlCache:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.data: dict[str, object] = {}
        self.lock = threading.Lock()
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    k, v = json.loads(line)
                    self.data[k] = v
                except ValueError:
                    continue  # interrupted write

    def get(self, k: str):
        return self.data.get(k)

    def put_many(self, items: dict[str, object]) -> None:
        if not items:
            return
        with self.lock:
            self.data.update(items)
            if self.path:
                with self.path.open("a") as f:
                    for k, v in items.items():
                        f.write(json.dumps([k, v], ensure_ascii=False) + "\n")
