"""Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, SIGIR 2009): score(d) = sum over lists of 1 / (k + rank(d))."""
from __future__ import annotations


def rrf(lists: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    first: dict[int, tuple[int, int]] = {}
    for li, items in enumerate(lists):
        for rank, x in enumerate(items, 1):
            score[x] = score.get(x, 0.0) + 1.0 / (k + rank)
            first.setdefault(x, (rank, li))
    return sorted(score, key=lambda x: (-score[x], first[x], x))
