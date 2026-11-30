"""Feedback terms from judged evidence (own code).
- evidence_terms: a passage's highest tf-idf terms (tf normalised by passage length) not already in the query
  (per-hop reformulation from found evidence, cf. Baleen / IRCoT, without generation).
- relevance_terms: relevance-model (RM3-style, Lavrenko & Croft 2001) term weights sum_e p(e) * tf(t,e)/|e| * idf(t), with the
  judge's probability p(e) as the relevance weight of each evidence passage."""
from __future__ import annotations

from .text import STOPWORDS


def _ok(t: str, exclude: set) -> bool:
    if t in exclude or t in STOPWORDS:
        return False
    if len(t) == 1 and t.isascii():
        return False
    return True


def evidence_terms(idx, cid: int, n: int, exclude: set) -> list[str]:
    tf = idx.chunk_terms(cid)
    total = sum(tf.values()) or 1
    scored = [(c / total * idx.idf(t), t) for t, c in tf.items() if _ok(t, exclude)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [t for _, t in scored[:n]]


def relevance_terms(idx, evidence: list[tuple[int, float]], n: int, exclude: set) -> list[str]:
    agg: dict[str, float] = {}
    for cid, p in evidence:
        tf = idx.chunk_terms(cid)
        total = sum(tf.values()) or 1
        for t, c in tf.items():
            if _ok(t, exclude):
                agg[t] = agg.get(t, 0.0) + p * c / total * idx.idf(t)
    return [t for t, _ in sorted(agg.items(), key=lambda x: (-x[1], x[0]))[:n]]
