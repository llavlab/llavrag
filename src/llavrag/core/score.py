"""Own scorer: R@k and AE@k from result rows (ranked_ids = corpus indices of the ranked unique documents).

usage: python -m llav_retrieve.score --dataset DS --data-dir DIR ROWS.jsonl [--start 0 --limit 350] [--json out.json]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data as D

KS = (1, 2, 5, 10)


def per_question(rows: list[dict], gold: dict[str, list[int]]) -> dict[str, dict]:
    out = {}
    for r in rows:
        qid = str(r["dataset_sample_id"])
        g = gold[qid]
        ranked = [int(x) for x in r["ranked_ids"]]
        m = {}
        for k in KS:
            top = set(ranked[:k])
            hit = sum(1 for x in g if x >= 0 and x in top)
            m[f"R@{k}"] = hit / len(g) if g else 0.0
            m[f"AE@{k}"] = 1.0 if g and hit == len(g) else 0.0
        out[qid] = m
    return out


def summary(pq: dict[str, dict]) -> dict:
    n = len(pq)
    keys = [f"{a}@{k}" for k in KS for a in ("R", "AE")]
    return {"n": n, **{k: round(100 * sum(v[k] for v in pq.values()) / max(n, 1), 2) for k in keys}}


def load_rows(path) -> list[dict]:
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[str(r["dataset_sample_id"])] = r  # last row per question wins
    return list(rows.values())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    recs, corpus = D.load(a.data_dir, a.dataset)
    gold = D.gold_doc_ids(recs, corpus, a.dataset)
    s = summary(per_question(load_rows(a.rows), gold))
    print(json.dumps(s))
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
