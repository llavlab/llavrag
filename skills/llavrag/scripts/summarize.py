#!/usr/bin/env python3
"""Compact view of `llavrag search --json` output (Python standard library only).

usage:
  llavrag search --index NAME -k 5 --json "QUESTION" | python3 summarize.py
  python3 summarize.py results.jsonl [--chars 600] [--min-p 0.2] [--states]

Prints, per question: rank, p, source file (and page or line), title, passage id and an excerpt. With --states (needs
`--log-states` in the search) it also prints one line per judge state: round, evidence ids, passages judged and the
best passages under that state.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def excerpt(text: str, chars: int) -> str:
    text = " ".join((text or "").split())
    if chars and len(text) > chars:
        text = text[:chars].rsplit(" ", 1)[0] + " ..."
    return text


def where(r: dict) -> str:
    src = Path(r["source"]).name if r.get("source") else "?"
    if r.get("page"):
        src += f" p.{r['page']}"
    if r.get("line"):
        src += f" line {r['line']}"
    return src


def show(res: dict, chars: int, min_p: float, states: bool, out=sys.stdout) -> None:
    print(f"Q: {res.get('question', '?')}", file=out)
    results = res.get("results", [])
    kept = [r for r in results if r.get("p", 0) >= min_p]
    for r in kept:
        print(f"{r['rank']:>3}. p={r['p']:.3f}  [{where(r)}]  {r.get('title') or ''}  (passage {r['passage_id']})",
              file=out)
        if chars >= 0:
            print(f"      {excerpt(r.get('text', ''), chars)}", file=out)
    if len(kept) < len(results):
        print(f"     ({len(results) - len(kept)} more below p={min_p})", file=out)
    if not results:
        print("     (no results)", file=out)
    extra = f", tier {res['tier']}" if res.get("tier") and res["tier"] != "standard" else ""
    print(f"     {res.get('judged_passages', '?')} passages judged ({res.get('judgments', '?')} judgments) in "
          f"{res.get('wall_s', 0):.1f}s{extra}", file=out)
    if states:
        if "states" not in res:
            print("     (no states: run the search with --json --log-states)", file=out)
        for st in res.get("states", []):
            state = st.get("state")
            if isinstance(state, str):
                try:
                    state = json.loads(state)
                except ValueError:
                    state = {}
            ev = len((state or {}).get("previously_retrieved_evidence") or [])
            judged = sorted(st.get("judged", []), key=lambda x: -x[2])
            best = ", ".join(f"{pid}:{p:.2f}" for pid, _row, p in judged[:5])
            print(f"     round {st.get('round')}: {len(judged)} judged, {ev} evidence passages in the state "
                  f"{st.get('evidence', [])}; best {best}", file=out)
        if res.get("window"):
            top = ", ".join(f"{pid}:{p:.2f}" for pid, p in res["window"][:10])
            n = len(res["window"])
            print(f"     final window (top {min(10, n)} of {n}): {top}", file=out)
    print(file=out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", help="JSON lines files (default: stdin)")
    ap.add_argument("--chars", type=int, default=300, help="excerpt length; 0 = whole passage, -1 = no text")
    ap.add_argument("--min-p", type=float, default=0.0, help="hide results below this p")
    ap.add_argument("--states", action="store_true", help="also summarise --log-states output")
    a = ap.parse_args(argv)
    streams = [open(f, encoding="utf-8") for f in a.files] or [sys.stdin]
    n = 0
    for stream in streams:
        for line in stream:
            line = line.strip()
            if not line.startswith("{"):
                continue  # progress or log lines
            show(json.loads(line), a.chars, a.min_p, a.states)
            n += 1
    if not n:
        print("no JSON results found (did the search use --json?)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
