"""One search pass: round 0 of llavRAG on its own, the baseline of "search once, then rerank with the same judge".

Round 0 is the hybrid pool (Reciprocal Rank Fusion of BM25 over the question and the dense question hits, 100
passages) scored by the same 4B judge against the question alone. It is what a search-once-and-rerank setup sees; the
later rounds of llavRAG search again from the evidence found. Two ways to get it:

  run_one_pass()       round 0 only, stopping there (about a third of the judge calls of a full search): built from
                       the retrieval core's own functions, in exactly the order of llavrag.core.engine round 0, so its
                       pool, judge state and probabilities equal round 0 of a full run (tests/test_onboarding.py);
  from_full_run()      the round-0 ranking taken from a full run's trace (`--compare`): both sides from one run.

Ranking: passages by their round-0 p (ties in pool order, as the engine ranks), one passage per corpus row, top k.
Nothing here changes the full search: the core is untouched."""
from __future__ import annotations

import time

from .core import state as S
from .core.fuse import rrf
from .core.text import query_terms
from .search import CoreDense, CoreJudge, default_config


def rank_round0(pool: list[tuple[int, float]], index, k: int) -> list[dict]:
    """[(chunk id, p)] in pool order -> ranked result dicts (rank, p, passage fields), one per corpus row, top k."""
    order = sorted(range(len(pool)), key=lambda i: (-pool[i][1], i))
    picks, seen = [], set()
    for i in order:
        cid, p = int(pool[i][0]), float(pool[i][1])
        d = index.describe(cid)
        if d["corpus_row"] in seen:
            continue
        seen.add(d["corpus_row"])
        picks.append({"rank": len(picks) + 1, "p": round(p, 6), **d})
        if len(picks) >= k:
            break
    return picks


def from_full_run(res: dict, index, k: int) -> list[dict]:
    """The one-pass ranking from a full run (needs res["trace"], i.e. search(..., log_states=True))."""
    return rank_round0([(c, p) for c, p in res["trace"]["r0"]], index, k)


def run_one_pass(index, judge_backend, dense, question: str, cfg=None) -> dict:
    """Round 0 only. Same output keys as llavrag.search.run_question where they apply; tier "one-pass"."""
    cfg = cfg or default_config()
    started = time.perf_counter()
    lex = index.lex
    judge, dn = CoreJudge(judge_backend), CoreDense(dense)
    # = llavrag.core.engine.Engine.run, round 0
    qt = query_terms(question, lex.cjk, cfg.stopwords)
    bm = [x for x, _ in lex.search(qt, cfg.r0_bm25)]
    dq = dn.search([{"text": question, "task": "question"}], cfg.dense_q_k, [])[0]
    dq_docs = [d for d, _ in dq]
    docs = []
    for d in dq_docs[: cfg.r0_dense]:
        docs.extend(lex.by_doc.get(int(d), []))
    pool0 = [x for x in rrf([bm, docs], cfg.rrf_k)][: cfg.r0_pool]
    st0 = S.state(question)
    p = judge.ask(st0, [lex.chunks[c] for c in pool0])
    pool = [(c, round(p[c], 6)) for c in pool0]
    results = rank_round0(pool, index, cfg.top_k)
    return {
        "question": question,
        "results": results,
        "ranked_ids": [r["corpus_row"] for r in results],
        "judged_passages": len(pool0),
        "judgments": len(pool0),
        "judge_calls": judge.requests,
        "dense_calls": dn.requests,
        "seconds": {"judge": round(judge.seconds, 3), "dense": round(dn.seconds, 3),
                    "wall": round(time.perf_counter() - started, 3)},
        "wall_s": round(time.perf_counter() - started, 3),
        "tier": "one-pass",
        "state": st0,
        "pool": [[c, pp] for c, pp in pool],
    }
