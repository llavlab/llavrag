"""llav-retrieve engine: one question through R0 (hybrid pool) -> R1 (evidence feedback) -> R2 (final step). Deterministic:
the same inputs, judge answers and dense results always give the same ranking (see DESIGN.md §2, §5)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from . import state as S
from .expand import evidence_terms, relevance_terms
from .fuse import rrf
from .text import name_spans, query_terms
from .lexical import norm_title


@dataclass
class Config:
    title_weight: float = 3.0       # GATE.md §1 CPU tuning (out/tune_bm25.json)
    stopwords: bool = True
    rrf_k: int = 60
    r0_bm25: int = 100
    r0_dense: int = 50
    r0_pool: int = 100
    dense_q_k: int = 100
    ev_n: int = 5
    r1_ev_queries: int = 3
    r1_ev_terms: int = 10
    r1_rm_terms: int = 20
    r1_per_query: int = 40
    r1_pool: int = 100
    r2_nexthop_ev: int = 3
    r2_nexthop_k: int = 20
    r2_qdense: int = 20
    r2_title_n: int = 10
    r2_max_new: int = 150
    r2_rescore: int = 40
    r2_restale: bool = False        # GATE.md §9 rev1: re-ask linked chunks judged only under the question-only state
    window: int = 30
    top_k: int = 10


class Engine:
    def __init__(self, cfg: Config, lex, dense, judge):
        self.cfg, self.lex, self.dense, self.judge = cfg, lex, dense, judge

    # -- helpers
    def _chunks(self, cids):
        return [self.lex.chunks[c] for c in cids]

    def _doc_chunks(self, docs):
        out = []
        for d in docs:
            out.extend(self.lex.by_doc.get(int(d), []))
        return out

    def run(self, question: str) -> dict:
        c, lex = self.cfg, self.lex
        t_start = time.perf_counter()
        j0, d0 = (self.judge.seconds, self.judge.requests, self.judge.passages), (self.dense.seconds, self.dense.requests)
        qt = query_terms(question, lex.cjk, c.stopwords)
        p: dict[int, float] = {}
        rnd: dict[int, int] = {}
        order: dict[int, int] = {}

        def note(cids, r):
            for x in cids:
                order.setdefault(x, len(order))
                rnd.setdefault(x, r)

        def ranked():
            return sorted(p, key=lambda x: (-p[x], rnd[x], order[x], x))

        def judged_docs():
            return {lex.chunks[x]["doc"] for x in p}

        trace = {}
        # R0: hybrid pool, question-only state
        bm = [x for x, _ in lex.search(qt, c.r0_bm25)]
        dq = self.dense.search([{"text": question, "task": "question"}], c.dense_q_k, [])[0]
        dq_docs = [d for d, _ in dq]
        pool0 = [x for x in rrf([bm, self._doc_chunks(dq_docs[: c.r0_dense])], c.rrf_k)][: c.r0_pool]
        note(pool0, 0)
        st0 = S.state(question)
        p.update(self.judge.ask(st0, self._chunks(pool0)))
        trace["r0"] = [[x, round(p[x], 6)] for x in pool0]
        # R1: evidence-conditioned lexical queries + relevance-model query
        e1 = ranked()[: c.ev_n]
        qset = set(qt)
        lists = []
        for x in e1[: c.r1_ev_queries]:
            terms = qt + evidence_terms(lex, x, c.r1_ev_terms, qset)
            lists.append([y for y, _ in lex.search(terms, c.r1_per_query, exclude=set(p))])
        rm = relevance_terms(lex, [(x, p[x]) for x in e1], c.r1_rm_terms, qset)
        lists.append([y for y, _ in lex.search(qt + rm, c.r1_per_query, exclude=set(p))])
        pool1 = [y for y in rrf(lists, c.rrf_k) if y not in p][: c.r1_pool]
        note(pool1, 1)
        st1 = S.state(question, self._chunks(e1))
        if pool1:
            p.update(self.judge.ask(st1, self._chunks(pool1)))
        trace["e1"] = e1
        trace["r1"] = [[x, round(p[x], 6)] for x in pool1]
        trace["r1_terms"] = {"rm": rm}
        # R2: final step
        rk = ranked()
        e2 = rk[: c.ev_n]
        jd = judged_docs()
        resc_set = set(rk[: c.r2_rescore])
        if c.r2_restale:
            # rev1: a chunk judged only in R0 (question-only state) and outside the re-score set can be a bridge passage that
            # only becomes relevant once the evidence is known; R2 links may reach it again and it is re-asked under st2.
            jd_ex = {lex.chunks[x]["doc"] for x in p if rnd[x] >= 1 or x in resc_set}
        else:
            jd_ex = jd
        new: dict[int, str] = {}
        if c.r2_nexthop_ev and c.r2_nexthop_k:
            qs = [{"text": f"{question}\nFound passage: {lex.chunks[x]['title']}\n{lex.chunks[x]['text']}", "task": "nexthop"}
                  for x in e2[: c.r2_nexthop_ev]]
            for hits in self.dense.search(qs, c.r2_nexthop_k, jd_ex):
                for d, _ in hits:
                    for y in lex.by_doc.get(d, []):
                        new.setdefault(y, "nexthop")
        if c.r2_qdense:
            left = [d for d in dq_docs if d not in jd][: c.r2_qdense]
            for y in self._doc_chunks(left):
                new.setdefault(y, "qdense")
        if c.r2_title_n:
            names = name_spans(question)
            for x in rk[: c.r2_title_n]:
                ch = lex.chunks[x]
                names |= name_spans(ch["title"] + ". " + ch["text"])
            for nm in sorted(names):
                for y in lex.by_title.get(norm_title(nm), []):
                    new.setdefault(y, "title")
        stale = {y for y in new if y in p and rnd[y] == 0 and y not in resc_set} if c.r2_restale else set()
        old_stale = {y: p[y] for y in stale}
        new = {y: ch for y, ch in new.items() if y not in p or y in stale}
        if len(new) > c.r2_max_new:
            new = dict(list(new.items())[: c.r2_max_new])
        resc = rk[: c.r2_rescore]
        note(list(new), 2)
        st2 = S.state(question, self._chunks(e2))
        ask = resc + list(new)
        pn = self.judge.ask(st2, self._chunks(ask)) if ask else {}
        old = {x: p[x] for x in resc}
        for x in resc:
            p[x] = (old[x] + pn[x]) / 2
        for x in new:
            p[x] = pn[x]
        trace["e2"] = e2
        trace["r2_rescore"] = [[x, round(old[x], 6), round(pn[x], 6)] for x in resc]
        trace["r2_added"] = [[x, new[x], round(pn[x], 6)] for x in new]
        if c.r2_restale:
            trace["r2_restale"] = [[x, round(old_stale[x], 6), round(pn[x], 6)] for x in new if x in old_stale]
        # final ranking: unique documents
        final = ranked()
        docs, seen = [], set()
        for x in final:
            d = lex.chunks[x]["doc"]
            if d not in seen:
                seen.add(d)
                docs.append((d, x))
            if len(docs) >= c.top_k:
                break
        wall = time.perf_counter() - t_start
        return {
            "ranked_ids": [d for d, _ in docs],
            "ranked_titles": [lex.chunks[x]["title"] for _, x in docs],
            "ranked_scores": [round(p[x], 6) for _, x in docs],
            "judged_passages": len(p),
            "judgments": len(pool0) + len(pool1) + len(ask),
            "judge_calls": self.judge.requests - j0[1],
            "dense_calls": self.dense.requests - d0[1],
            "seconds": {"judge": round(self.judge.seconds - j0[0], 3), "dense": round(self.dense.seconds - d0[0], 3),
                        "wall": round(wall, 3)},
            "window": [[x, round(p[x], 6)] for x in final[: c.window]],
            "tail": [[x, round(p[x], 6)] for x in final[c.window: c.window + 40]],
            "state_final": st2,
            "trace": trace,
            "config": asdict(c),
        }
