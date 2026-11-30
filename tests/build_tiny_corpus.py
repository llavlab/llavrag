#!/usr/bin/env python3
"""Test corpus = the paragraphs of MuSiQue (CC BY 4.0) dev questions q0-9, in corpus order, from a multi-hop
benchmark release in the common JSON layout (musique.json = questions with their paragraphs, musique_corpus.json =
the passage corpus [{title, text}]). Only development questions are used.
Writes:
  tests/data/musique-dev10/passages.jsonl     for `llavrag index` (one passage per line)
  tests/data/musique-dev10/questions.json     the 10 questions + gold titles
usage: python -I tests/build_tiny_corpus.py DATA_DIR [OUT_DIR]   (reads third-party data: run with -I)"""
import json
import sys
from pathlib import Path

DS = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "data"
N = 10
samples = json.loads((DS / "musique.json").read_text())[:N]
corpus = json.loads((DS / "musique_corpus.json").read_text())
want = {(p["title"].strip(), (p.get("paragraph_text") or p.get("text") or "")) for s in samples for p in s["paragraphs"]}
rows = [c for c in corpus if (c["title"].strip(), c["text"]) in want]
missing = len(want) - len({(c["title"].strip(), c["text"]) for c in rows})
d1 = OUT / "musique-dev10"
d1.mkdir(parents=True, exist_ok=True)
with (d1 / "passages.jsonl").open("w") as f:
    for i, c in enumerate(rows):
        f.write(json.dumps({"title": c["title"], "text": c["text"], "source": f"musique-dev10#{i}"}, ensure_ascii=False) + "\n")
qs = [{"index": i, "id": s["id"], "question": s["question"].strip(),
       "gold_titles": [p["title"] for p in s["paragraphs"] if p["is_supporting"]]} for i, s in enumerate(samples)]
(d1 / "questions.json").write_text(json.dumps(qs, indent=1, ensure_ascii=False))
print(f"{len(rows)} passages for {N} dev questions (missing {missing}) -> {d1}")
