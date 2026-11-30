#!/usr/bin/env python3
"""Run the package's standard tier over benchmark questions (one JSON row per question, with every judge state).
Loads models once through llavrag.Searcher (same placement and backends as `llavrag search`) and calls
llavrag.search.run_question with the question text exactly as in the dataset (the CLI strips whitespace).
usage: python -I run_package.py --index DIR --data-dir D --dataset DS --out OUT.jsonl [--start 0 --limit 20]
                                [--device auto] [--embed-device auto|mlx|mps|cpu|swap] [--judge-batch 8]"""
import argparse
import json
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True)
ap.add_argument("--data-dir", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=20)
ap.add_argument("--device", default=None)
ap.add_argument("--embed-device", default=None)
ap.add_argument("--judge-batch", type=int, default=None)
ap.add_argument("--judge-bits", type=int, default=None)
a = ap.parse_args()
from llavrag.core import data as D  # noqa: E402
from llavrag.engine import Searcher  # noqa: E402
from llavrag.search import run_question  # noqa: E402

recs = json.loads((Path(a.data_dir) / f"{a.dataset}.json").read_text())[a.start:a.start + a.limit]
t = time.time()
s = Searcher(Path(a.index), device=a.device, embed_device=a.embed_device, judge_batch=a.judge_batch,
             judge_bits=a.judge_bits)
load_s = time.time() - t
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as f:
    for i, rec in enumerate(recs):
        res = run_question(s.index, s.judge, s.dense, rec["question"], s.cfg, log_states=True)
        row = {"dataset": a.dataset, "question_index": a.start + i, "dataset_sample_id": D.question_id(rec),
               "question": rec["question"], "load_s": round(load_s, 1), "placement": s.plan.describe(), **res}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        print(f"[{a.start + i}] judged={res['judged_passages']} wall={res['wall_s']:.1f}s", flush=True)
s.close()
