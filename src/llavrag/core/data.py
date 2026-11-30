"""Benchmark data in the HippoRAG-2 release format ({ds}.json + {ds}_corpus.json) and gold passages (own code)."""
from __future__ import annotations

import json
from pathlib import Path


def load(data_dir: str | Path, dataset: str) -> tuple[list[dict], list[dict]]:
    d = Path(data_dir)
    return json.loads((d / f"{dataset}.json").read_text()), json.loads((d / f"{dataset}_corpus.json").read_text())


def _maybe(v):
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            import ast
            return ast.literal_eval(v)
    return v


def question_id(rec: dict) -> str:
    return str(rec.get("id") or rec.get("_id"))


def gold_passages(rec: dict, kind: str) -> list[tuple[str, str]]:
    """(title, text) of the supporting passages. kind: musique | 2wiki | hotpot (from the dataset name)."""
    if kind == "musique":
        return [(p["title"], p["paragraph_text"]) for p in _maybe(rec["paragraphs"]) if str(p.get("is_supporting")) in ("True", "true", "1")]
    sup = {t for t, _ in _maybe(rec["supporting_facts"])}
    joiner = " " if kind == "2wiki" else ""
    out, seen = [], set()
    for title, sents in _maybe(rec["context"]):
        if title in sup and title not in seen:
            seen.add(title)
            out.append((title, joiner.join(sents)))
    return out


def kind_of(dataset: str) -> str:
    d = dataset.lower()
    return "musique" if d.startswith("musique") else "2wiki" if "2wiki" in d else "hotpot"


def gold_doc_ids(records: list[dict], corpus: list[dict], dataset: str) -> dict[str, list[int]]:
    """question id -> corpus indices of its gold passages (-1 if a gold passage is not in the corpus)."""
    kind = kind_of(dataset)
    by_pair = {}
    by_title: dict[str, list[int]] = {}
    for i, c in enumerate(corpus):
        by_pair.setdefault((c["title"], c["text"]), i)
        by_title.setdefault(c["title"], []).append(i)
    norm = lambda s: " ".join(s.split())
    by_npair = {}
    for i, c in enumerate(corpus):
        by_npair.setdefault((c["title"], norm(c["text"])), i)
    out = {}
    for r in records:
        ids = []
        for t, x in gold_passages(r, kind):
            i = by_pair.get((t, x))
            if i is None:
                i = by_npair.get((t, norm(x)))
            if i is None and len(by_title.get(t, [])) == 1:
                i = by_title[t][0]
            ids.append(-1 if i is None else i)
        out[question_id(r)] = ids
    return out
