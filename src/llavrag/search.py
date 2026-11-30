"""The llavRAG standard tier, in process, on the retrieval core (llavrag.core, "llav-retrieve" v0.3, frozen config).

One question runs three rounds (llavrag.core.engine):
  R0  hybrid pool: Reciprocal Rank Fusion of BM25(question) top-100 (title weight 3) and dense(question) top-50
      documents -> 100 chunks, judged by the 4B under the question-only state;
  R1  evidence feedback: one BM25 query per top-3 evidence passage (question terms + that passage's 10 highest tf-idf
      terms) and one relevance-model query (question terms + 20 terms weighted by the judge's probabilities), fused ->
      100 new chunks, judged with the top-5 evidence in the state;
  R2  final step: dense next-hop queries (question + each of the top-3 passages), the next dense question hits, exact
      title links; the current top-40 are re-scored and the new chunks scored with the new top-5 evidence in the state
      (r2_restale: chunks reached again by R2 links that were judged only under the question-only state are re-asked).
Ranking: chunks by p; the top-k unique documents are returned.

This module is the boundary between the core and the package's in-process models:
  CoreJudge  the core's judge interface (ask(state, chunks) -> {chunk id: p}) over any judge backend (the in-process
             4B, your own HTTP endpoint or a plugin; llavrag.judges), with the core client's request semantics:
             per-question answer cache, cache misses in order, requests of 200 candidates;
  CoreDense  the core's dense interface (search(queries, k, exclude_docs)) over the in-process DenseSearch."""
from __future__ import annotations

import time
from dataclasses import asdict, replace

from .core import state as S
from .core.cache import JsonlCache, key
from .core.engine import Config, Engine

FROZEN_OVERRIDES = {"r2_restale": True}   # frozen v0.3 configuration (engine defaults + these overrides)
WORDING = "none"                            # frozen judge-state wording (no criteria prose in candidate questions)
REQUEST_SIZE = 200                          # candidates per judge request (the core client's batch)
CORE = "llav-retrieve v0.3"


def default_config(**overrides) -> Config:
    """The frozen v0.3 engine configuration, with optional overrides (e.g. top_k)."""
    return Config(**{**FROZEN_OVERRIDES, **overrides})


class CoreJudge:
    """Core judge interface over a judge backend: backend(state: str, questions: dict) -> {question id: p}.
    Same semantics as the core's HTTP client (llavrag.core.judge.Judge) with an in-memory cache: candidate questions
    built by llavrag.core.state.candidate, cache keys = core cache keys, misses asked in order in requests of `batch`."""

    def __init__(self, backend, *, batch: int = REQUEST_SIZE, wording: str = WORDING, log: list | None = None):
        self.backend, self.batch, self.wording, self.log = backend, batch, wording, log
        self.cache = JsonlCache(None)
        self.requests = 0
        self.passages = 0
        self.seconds = 0.0

    def ask(self, state: str, chunks: list[dict]) -> dict[int, float]:
        qs = {c["id"]: S.candidate(c, self.wording) for c in chunks}
        keys = {cid: key("judge", state, q) for cid, q in qs.items()}
        out, miss = {}, []
        for cid, k in keys.items():
            v = self.cache.get(k)
            if v is None:
                miss.append(cid)
            else:
                out[cid] = float(v)
        new = {}
        for i in range(0, len(miss), self.batch):
            part = miss[i:i + self.batch]
            t = time.perf_counter()
            answers = self.backend(state, {f"c{cid}": qs[cid] for cid in part})
            self.seconds += time.perf_counter() - t
            self.requests += 1
            self.passages += len(part)
            for cid in part:
                p = answers.get(f"c{cid}")
                if not isinstance(p, (int, float)) or isinstance(p, bool):
                    raise RuntimeError(f"judge gave no probability for c{cid}: {str(p)[:200]}")
                out[cid] = float(p)
                new[keys[cid]] = float(p)
        self.cache.put_many(new)
        if self.log is not None:
            self.log.append({"state": state, "judged": [[cid, out[cid]] for cid in qs]})
        return out


class CoreDense:
    """Core dense interface over llavrag.embed.DenseSearch: search(queries, k, exclude_docs) -> [[(doc, cosine)]]."""

    def __init__(self, dense):
        self.dense = dense
        self.requests = 0
        self.seconds = 0.0

    def search(self, queries: list[dict], k: int, exclude_docs) -> list[list[tuple[int, float]]]:
        ex = sorted(set(int(x) for x in exclude_docs))
        t = time.perf_counter()
        res = self.dense.search(queries, k, ex)
        self.seconds += time.perf_counter() - t
        self.requests += 1
        return [[(int(d), float(s)) for d, s in q] for q in res]


def _rounds(log: list, res: dict, lex) -> list[dict]:
    """Label the judge calls of one question with their round (R0 always asks; R1 only with new candidates; R2 only if
    something is re-scored or added) and attach the evidence chunk ids of each state."""
    tr = res["trace"]
    labels = [0] + ([1] if tr["r1"] else []) + ([2] if (tr["r2_rescore"] or tr["r2_added"]) else [])
    out = []
    for rnd, entry in zip(labels, log):
        item = {"round": rnd, "state": entry["state"]}
        if rnd == 1:
            item["evidence"] = tr["e1"]
        elif rnd == 2:
            item["evidence"] = tr["e2"]
        item["judged"] = [[cid, lex.chunks[cid]["doc"], p] for cid, p in entry["judged"]]
        out.append(item)
    return out


def run_question(index, judge_backend, dense, question: str, cfg: Config | None = None, *,
                 log_states: bool = False) -> dict:
    """One question through the core engine. index: llavrag.index.Index; judge_backend: a judge backend callable
    (llavrag.judges); dense: llavrag.embed.DenseSearch."""
    cfg = cfg or default_config()
    started = time.perf_counter()
    lex = index.lex
    log = [] if log_states else None
    judge = CoreJudge(judge_backend, log=log)
    engine = Engine(cfg, lex, CoreDense(dense), judge)
    res = engine.run(question)
    ranked = [(int(c), float(p)) for c, p in res["window"] + res["tail"]]   # final chunk order (top window + 40)
    picks, seen = [], set()
    for c, p in ranked:
        d = lex.chunks[c]["doc"]
        if d not in seen:
            seen.add(d)
            picks.append((c, p))
        if len(picks) >= cfg.top_k:
            break
    if [lex.chunks[c]["doc"] for c, _ in picks] != res["ranked_ids"][: len(picks)]:
        raise RuntimeError("internal: chunk window does not reproduce the engine's ranking")
    if len(picks) < len(res["ranked_ids"]):  # a ranked document whose best chunk lies beyond the window
        for d, p in zip(res["ranked_ids"][len(picks):], res["ranked_scores"][len(picks):]):
            picks.append((lex.by_doc[d][0], float(p)))
    results = [{"rank": rank, "p": round(p, 6), **index.describe(c)} for rank, (c, p) in enumerate(picks, 1)]
    out = {
        "question": question,
        "results": results,
        "ranked_ids": [r["corpus_row"] for r in results],
        "judged_passages": res["judged_passages"],
        "judgments": res["judgments"],
        "judge_calls": res["judge_calls"],
        "dense_calls": res["dense_calls"],
        "seconds": res["seconds"],
        "wall_s": round(time.perf_counter() - started, 3),
        "tier": "standard",
        "core": CORE,
        "wording": WORDING,
        "config": asdict(cfg),
    }
    if log_states:
        out["states"] = _rounds(log, res, lex)
        out["window"] = res["window"]
        out["trace"] = res["trace"]
    return out


__all__ = ["Config", "CoreDense", "CoreJudge", "default_config", "run_question", "replace", "FROZEN_OVERRIDES", "WORDING"]
