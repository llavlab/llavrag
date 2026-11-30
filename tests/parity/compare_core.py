#!/usr/bin/env python3
"""Compare package rows (run_package.py) with reference rows (llavrag.core.run / the frozen runner, same questions):
per question top-10 document set and order, and |dp| over every judged probability in the trace (R0, R1, R2 re-score
and additions; both sides rounded to 6 decimals as logged by the core) and over the top-30 window.
usage: compare_core.py REF.jsonl PKG.jsonl [--json OUT]"""
import json
import sys


def load(path):
    return {str(r["dataset_sample_id"]): r for r in map(json.loads, filter(str.strip, open(path)))}


def probs(tr):
    out = {}
    for c, p in tr["r0"]:
        out[("r0", c)] = p
    for c, p in tr["r1"]:
        out[("r1", c)] = p
    for c, old, new in tr["r2_rescore"]:
        out[("r2", c)] = new
    for c, _, p in tr["r2_added"]:
        out[("r2", c)] = p
    return out


ref, pkg = load(sys.argv[1]), load(sys.argv[2])
qids = [q for q in ref if q in pkg]
rows, set_eq, ord_eq, maxdp, maxdp_win, keys_eq = [], 0, 0, 0.0, 0.0, 0
for q in qids:
    a, b = ref[q], pkg[q]
    ra, rb = [int(x) for x in a["ranked_ids"]][:10], [int(x) for x in b["ranked_ids"]][:10]
    pa, pb = probs(a["trace"]), probs(b["trace"])
    same_keys = set(pa) == set(pb)
    common = set(pa) & set(pb)
    dp = max((abs(pa[k] - pb[k]) for k in common), default=0.0)
    wa, wb = dict(map(tuple, a["window"])), dict(map(tuple, b["window"]))
    dpw = max((abs(wa[k] - wb[k]) for k in set(wa) & set(wb)), default=0.0)
    set_eq += set(ra) == set(rb)
    ord_eq += ra == rb
    keys_eq += same_keys
    maxdp, maxdp_win = max(maxdp, dp), max(maxdp_win, dpw)
    rows.append({"qid": q, "set_equal": set(ra) == set(rb), "order_equal": ra == rb, "judged_same_chunks": same_keys,
                 "judged": len(pa), "max_dp": round(dp, 6), "window_same": list(wa) == list(wb), "max_dp_window": round(dpw, 6)})
n = len(qids)
summary = {"n": n, "top10_set_equal": set_eq, "top10_order_equal": ord_eq, "judged_same_chunks": keys_eq,
           "max_abs_dp_all_judged": round(maxdp, 6), "max_abs_dp_window": round(maxdp_win, 6),
           "top10_set_exact_match_rate": round(set_eq / max(n, 1), 4)}
print(json.dumps(summary))
for r in rows:
    if not (r["set_equal"] and r["judged_same_chunks"] and r["max_dp"] == 0):
        print(json.dumps(r))
if "--json" in sys.argv:
    json.dump({"summary": summary, "questions": rows}, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
