"""Judge HTTP client with an answer cache (the `noul` decision protocol: POST {"state", "questions"} to the judge URL,
used exactly as given). mode "live": misses go to the server in batches; mode "cache": a miss raises NeedJudge (phase
runs). Answer probability = answers[k].prob, else .noul (the yes/no probability)."""
from __future__ import annotations

import time

from . import net
from .cache import JsonlCache, key
from .state import candidate


class NeedJudge(Exception):
    pass


def _prob(ans) -> float | None:
    if not isinstance(ans, dict):
        return None
    for f in ("prob", "noul"):
        v = ans.get(f)
        if isinstance(v, (int, float)):
            return float(v)
    return None


class Judge:
    def __init__(self, url: str | None, cache: JsonlCache, *, mode: str = "live", batch: int = 200, timeout: float = 1800.0,
                 wording: str = "none", model: str | None = None):
        self.url = None
        if url:
            self.url = url.rstrip("/")
        self.cache, self.mode, self.batch, self.timeout = cache, mode, batch, timeout
        self.wording, self.model = wording, model
        self.requests = 0
        self.passages = 0
        self.seconds = 0.0

    def ask(self, state: str, chunks: list[dict]) -> dict[int, float]:
        qs = {c["id"]: candidate(c, self.wording) for c in chunks}
        keys = {cid: key("judge", state, q) for cid, q in qs.items()}
        out, miss = {}, []
        for cid, k in keys.items():
            v = self.cache.get(k)
            if v is None:
                miss.append(cid)
            else:
                out[cid] = float(v)
        if miss:
            if self.mode != "live" or not self.url:
                raise NeedJudge(len(miss))
            new = {}
            for i in range(0, len(miss), self.batch):
                part = miss[i:i + self.batch]
                payload = {"state": state, "questions": {f"c{cid}": qs[cid] for cid in part}}
                if self.model:
                    payload["model"] = self.model
                t = time.perf_counter()
                data = net.post(self.url, payload, self.timeout)
                self.seconds += time.perf_counter() - t
                self.requests += 1
                self.passages += len(part)
                answers = data.get("answers") or {}
                for cid in part:
                    p = _prob(answers.get(f"c{cid}"))
                    if p is None:
                        raise RuntimeError(f"judge gave no probability for c{cid}: {str(answers.get(f'c{cid}'))[:200]}")
                    out[cid] = p
                    new[keys[cid]] = p
            self.cache.put_many(new)
        return out
