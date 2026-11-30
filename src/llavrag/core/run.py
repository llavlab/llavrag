"""Run llav-retrieve over a dataset slice (resumable; one JSON row per finished question).

python -m llav_retrieve.run --dataset musique --data-dir D --index I.sqlite --out O.jsonl --start 0 --limit 350 \
    --judge-url U [--judge-mode live|cache] --judge-cache J.jsonl --dense-url V [--dense-mode live|cache] --dense-cache C.jsonl
Phase runs (one GPU): --judge-mode cache with the dense server up, then --dense-mode cache with the judge up, alternating;
a question that needs a missing answer stops (counted as pending) and finishes in a later phase. Exit 0 = all done, 3 = pending."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import data as D
from .cache import JsonlCache
from .dense import Dense, NeedDense
from .engine import Config, Engine
from .judge import Judge, NeedJudge
from .lexical import LexIndex


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--qids", default="", help="comma-separated question indexes (overrides start/limit)")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--judge-mode", default="live", choices=("live", "cache"))
    ap.add_argument("--judge-cache", required=True)
    ap.add_argument("--judge-batch", type=int, default=200)
    ap.add_argument("--dense-url", default="")
    ap.add_argument("--dense-mode", default="live", choices=("live", "cache"))
    ap.add_argument("--dense-cache", required=True)
    ap.add_argument("--dense-dataset", default="", help="dataset name on the dense server (default --dataset)")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--config", default="", help="JSON overrides of engine Config fields")
    a = ap.parse_args(argv)

    recs, corpus = D.load(a.data_dir, a.dataset)
    cfg = Config(**(json.loads(a.config) if a.config else {}))
    lex = LexIndex(a.index, title_weight=cfg.title_weight)
    if lex.meta["docs"] != len(corpus):
        raise SystemExit(f"index has {lex.meta['docs']} docs, corpus {len(corpus)}")
    if a.qids:
        sel = [(int(i), recs[int(i)]) for i in a.qids.split(",") if i.strip()]
    else:
        end = None if a.limit is None else a.start + a.limit
        sel = [(a.start + i, r) for i, r in enumerate(recs[a.start:end])]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(json.loads(line)["dataset_sample_id"])
            except (ValueError, KeyError):
                pass
    todo = [(i, r) for i, r in sel if D.question_id(r) not in done]
    jc, dc = JsonlCache(a.judge_cache), JsonlCache(a.dense_cache)
    lock = threading.Lock()
    local = threading.local()
    stats = {"done": 0, "pending_judge": 0, "pending_dense": 0, "errors": 0}
    t0 = time.perf_counter()

    def engine():
        e = getattr(local, "engine", None)
        if e is None:
            judge = Judge(a.judge_url or None, jc, mode=a.judge_mode, batch=a.judge_batch)
            dense = Dense(a.dense_url or None, a.dense_dataset or a.dataset, dc, mode=a.dense_mode)
            e = local.engine = Engine(cfg, lex, dense, judge)
        return e

    def one(item):
        qi, rec = item
        qid = D.question_id(rec)
        try:
            res = engine().run(rec["question"])
        except NeedJudge:
            with lock:
                stats["pending_judge"] += 1
            return
        except NeedDense:
            with lock:
                stats["pending_dense"] += 1
            return
        except Exception as err:  # keep long runs alive; a re-run retries the question
            with lock:
                stats["errors"] += 1
            print(f"[{qi}] {qid} ERROR {err!r}\n{traceback.format_exc()[-1500:]}", file=sys.stderr, flush=True)
            return
        row = {"dataset": a.dataset, "system": "llav-retrieve", "question_index": qi, "dataset_sample_id": qid,
               "question": rec["question"], **res,
               "retrieved_docs": [f"{corpus[d]['title']}\n{corpus[d]['text']}" for d in res["ranked_ids"]]}
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["done"] += 1
        print(f"[{qi}] {qid} judged={res['judged_passages']} calls={res['judge_calls']} dense={res['dense_calls']} "
              f"wall={res['seconds']['wall']:.1f}s", flush=True)

    print(f"{a.dataset}: {len(sel)} selected, {len(sel) - len(todo)} done before, {len(todo)} to run "
          f"(judge {a.judge_mode}, dense {a.dense_mode})", flush=True)
    with ThreadPoolExecutor(max(1, a.concurrency)) as ex:
        list(ex.map(one, todo))
    pend = stats["pending_judge"] + stats["pending_dense"]
    print(f"{a.dataset}: done {stats['done']}, pending judge {stats['pending_judge']} dense {stats['pending_dense']}, "
          f"errors {stats['errors']}, {time.perf_counter() - t0:.0f}s -> {out}", flush=True)
    return 1 if stats["errors"] else (3 if pend else 0)


if __name__ == "__main__":
    sys.exit(main())
