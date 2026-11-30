"""Dense retrieval client for the llavRAG dense server (POST /search; our Qwen3-Embedding server) with a result cache.
mode "live": cache misses go to the server; mode "cache": a miss raises NeedDense (phase runs on a single GPU)."""
from __future__ import annotations

import time

from . import net
from .cache import JsonlCache, key


class NeedDense(Exception):
    pass


class Dense:
    def __init__(self, url: str | None, dataset: str, cache: JsonlCache, mode: str = "live", timeout: float = 300.0):
        self.url = (url.rstrip("/") + ("" if url.rstrip("/").endswith("/search") else "/search")) if url else None
        self.dataset, self.cache, self.mode, self.timeout = dataset, cache, mode, timeout
        self.requests = 0
        self.seconds = 0.0

    def search(self, queries: list[dict], k: int, exclude_docs) -> list[list[tuple[int, float]]]:
        ex = sorted(set(int(x) for x in exclude_docs))
        kk = key("dense", self.dataset, queries, k, ex)
        hit = self.cache.get(kk)
        if hit is None:
            if self.mode != "live" or not self.url:
                raise NeedDense(kk)
            t = time.perf_counter()
            res = net.post(self.url, {"dataset": self.dataset, "queries": queries, "k": k, "exclude": ex}, self.timeout)
            self.seconds += time.perf_counter() - t
            self.requests += 1
            hit = [[[int(d), float(s)] for d, s in q] for q in res["results"]]
            self.cache.put_many({kk: hit})
        return [[(int(d), float(s)) for d, s in q] for q in hit]
