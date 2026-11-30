#!/usr/bin/env python3
"""Build a llavrag index over a multi-hop benchmark corpus in the common JSON layout ({ds}_corpus.json = [{title, text}]),
one corpus row per passage (source "{ds}#{i}"). --vectors imports precomputed Qwen3-Embedding-4B corpus vectors
(row-aligned .npy) so that a parity run uses exactly the reference dense index; without it the package embeds.
--check-lex compares the built lex.sqlite with another index built by the retrieval core (chunks + token columns).
usage: python -I make_bench_index.py DATA_DIR DATASET OUT_DIR [--vectors V.npy] [--check-lex REF.sqlite]"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("data_dir")
ap.add_argument("dataset")
ap.add_argument("out")
ap.add_argument("--vectors", default="")
ap.add_argument("--check-lex", default="")
a = ap.parse_args()
from llavrag.index import build_rows  # noqa: E402

corpus = json.loads((Path(a.data_dir) / f"{a.dataset}_corpus.json").read_text())
rows = [{"title": c["title"], "text": c["text"], "source": f"{a.dataset}#{i}", "heading": ""} for i, c in enumerate(corpus)]
vectors = np.load(a.vectors) if a.vectors else None
if vectors is None:
    raise SystemExit("this helper only imports vectors (use `llavrag index` on a JSONL file to embed)")
m = build_rows(rows, Path(a.out), vectors=vectors, embedder_name=f"imported:{Path(a.vectors).name}",
               extra={"sources": [str(Path(a.data_dir) / f"{a.dataset}_corpus.json")]})
print(json.dumps({k: m[k] for k in ("passages", "chunks", "embedder", "build_s")}))
if a.check_lex:
    q = "SELECT c.id, c.doc, c.part, c.title, c.text, l.title, l.body FROM chunks c JOIN lex l ON l.rowid = c.id ORDER BY c.id"
    mine = sqlite3.connect(f"file:{Path(a.out) / 'lex.sqlite'}?mode=ro", uri=True).execute(q).fetchall()
    ref = sqlite3.connect(f"file:{a.check_lex}?mode=ro", uri=True).execute(q).fetchall()
    same = mine == ref
    print(json.dumps({"lex_rows": len(mine), "ref_rows": len(ref), "identical_chunks_and_tokens": same}))
    sys.exit(0 if same else 1)
