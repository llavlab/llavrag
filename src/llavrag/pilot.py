"""`llavrag pilot QUESTIONS.jsonl`: a measured comparison on your own documents.

Each line of the file is {"question": "...", "expect": ["file-a.pdf", "notes/file-b.docx"]}: a question and the files
that hold the facts its answer needs (written by you or your agent after reading the documents). An expected item can
also be {"file": "team-directory.md", "contains": "Warehouse team"}: then only a passage of that file containing the
phrase counts (for files split into several passages). Every question is
searched once; from that run come both sides of the comparison:
  one pass   round 0: hybrid search scored by the same judge against the question alone (search once, then rerank);
  llavRAG    the full search, which follows the evidence over three rounds.
A question counts as answered when every expected source (a file, or a passage of it) is among the top k passages
(default 5). The report gives the
counts for both sides, a row per question and the evidence chains of the biggest wins. Fully local: nothing leaves the
machine."""
from __future__ import annotations

import json
import sys
import textwrap
import time
from pathlib import Path


def load_questions(path: str) -> list[dict]:
    out = []
    for n, line in enumerate(Path(path).expanduser().read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{path}:{n}: not JSON ({e.msg}); expected {{\"question\": ..., \"expect\": [...]}}")
        q = row.get("question")
        exp = row.get("expect", row.get("expected_files", row.get("sources")))
        if isinstance(exp, (str, dict)):
            exp = [exp]
        if not isinstance(q, str) or not q.strip() or not isinstance(exp, list) or not exp:
            raise SystemExit(f"{path}:{n}: needs a \"question\" string and a non-empty \"expect\" list of file names")
        items = []
        for e in exp:
            if isinstance(e, dict) and isinstance(e.get("file"), str):
                items.append({"file": e["file"], "contains": str(e.get("contains") or "")})
            elif isinstance(e, str):
                items.append({"file": e, "contains": ""})
            else:
                raise SystemExit(f"{path}:{n}: an expected item is a file name or {{\"file\": ..., \"contains\": ...}}")
        out.append({"question": q.strip(), "expect": items})
    if not out:
        raise SystemExit(f"{path}: no questions")
    return out


def file_match(source: str | None, expect: str) -> bool:
    """An expected file matches a passage's source by relative path suffix, or by file name when no folder is given."""
    if not source:
        return False
    s = Path(source).as_posix().casefold()
    e = expect.strip().replace("\\", "/").removeprefix("./").casefold()
    return s == e or s.endswith("/" + e) or ("/" not in e and s.rsplit("/", 1)[-1] == e)


def _norm(text: str) -> str:
    return " ".join((text or "").split()).casefold()


def item_match(r: dict, e: dict) -> bool:
    return file_match(r.get("source"), e["file"]) and (not e["contains"] or _norm(e["contains"]) in _norm(r.get("text")))


def label(e: dict) -> str:
    return e["file"] + (f' ("{e["contains"]}")' if e["contains"] else "")


def found(results: list[dict], expect: list[dict]) -> list[int | None]:
    """For each expected item, the rank of its best passage in `results`, or None."""
    return [next((r["rank"] for r in results if item_match(r, e)), None) for e in expect]


def evaluate(searcher, questions: list[dict], k: int, progress=None) -> dict:
    from .onepass import from_full_run
    sources = [f["path"] for f in json.loads((searcher.index_dir / "llavrag-index.json").read_text())["files"]]
    rows, t0 = [], time.time()
    for i, item in enumerate(questions, 1):
        unknown = [e["file"] for e in item["expect"] if not any(file_match(s, e["file"]) for s in sources)]
        res = searcher.search(item["question"], top_k=k, log_states=True)
        full = from_full_run(res, searcher.index, 10 ** 9)
        one = full[:k]
        r0 = {r["passage_id"]: r for r in full}
        lv, op = found(res["results"], item["expect"]), found(one, item["expect"])
        rows.append({
            "n": i, "question": item["question"], "expect": [label(e) for e in item["expect"]], "unknown_files": unknown,
            "llavrag": {"found": sum(x is not None for x in lv), "ranks": lv, "all": all(x is not None for x in lv)},
            "one_pass": {"found": sum(x is not None for x in op), "ranks": op, "all": all(x is not None for x in op)},
            "results": [{"rank": r["rank"], "p": r["p"], "source": r["source"], "page": r.get("page"),
                         "title": r["title"], "text": r["text"],
                         "round0_p": r0.get(r["passage_id"], {}).get("p"),
                         "round0_rank": r0.get(r["passage_id"], {}).get("rank")} for r in res["results"]],
            "one_pass_results": [{"rank": r["rank"], "p": r["p"], "source": r["source"], "title": r["title"]}
                                 for r in one],
            "seconds": res["wall_s"], "judgments": res["judgments"],
        })
        if progress:
            progress(i, len(questions), rows[-1])
    n = len(rows)
    summary = {
        "questions": n, "k": k, "seconds": round(time.time() - t0, 1),
        "all_found": {"one_pass": sum(r["one_pass"]["all"] for r in rows), "llavrag": sum(r["llavrag"]["all"] for r in rows)},
        "files_found": {"one_pass": sum(r["one_pass"]["found"] for r in rows),
                        "llavrag": sum(r["llavrag"]["found"] for r in rows),
                        "needed": sum(len(r["expect"]) for r in rows)},
        "wins": [r["n"] for r in rows if r["llavrag"]["found"] > r["one_pass"]["found"]],
        "losses": [r["n"] for r in rows if r["llavrag"]["found"] < r["one_pass"]["found"]],
        "unknown_files": sorted({e for r in rows for e in r["unknown_files"]}),
    }
    return {"summary": summary, "rows": rows}


def render(rep: dict, index_name: str, chains: int = 2, out=None) -> None:
    out = out or sys.stdout
    w = lambda s="": print(s, file=out)  # noqa: E731
    s, rows = rep["summary"], rep["rows"]
    k = s["k"]
    w(f"llavrag pilot: {s['questions']} questions on index '{index_name}', top {k} passages each "
      f"({s['seconds']:.0f} s)")
    w()
    w(f"  {'#':>2}  {'one pass':<9} {'llavRAG':<8} question")
    for r in rows:
        q = r["question"] if len(r["question"]) <= 70 else r["question"][:67] + "..."
        mark = " +" if r["n"] in s["wins"] else (" -" if r["n"] in s["losses"] else "  ")
        w(f"  {r['n']:>2}  {r['one_pass']['found']}/{len(r['expect']):<7} {r['llavrag']['found']}/{len(r['expect']):<5}"
          f"{mark} {q}")
    w()
    n = s["questions"]
    head1, head2 = f"Every needed source in the top {k}:", "Needed sources found:"
    width = max(len(head1), len(head2)) + 2
    w(f"{head1:<{width}}one pass {s['all_found']['one_pass']} of {n} questions, llavRAG {s['all_found']['llavrag']} of {n}")
    f = s["files_found"]
    w(f"{head2:<{width}}one pass {f['one_pass']} of {f['needed']}, llavRAG {f['llavrag']} of {f['needed']}")
    w(f"llavRAG found more on {len(s['wins'])} question(s), fewer on {len(s['losses'])}"
      + (f" (+ = {', '.join(map(str, s['wins']))}" if s["wins"] else "")
      + (f"; - = {', '.join(map(str, s['losses']))}" if s["losses"] else "") + (")" if s["wins"] else ""))
    if s["unknown_files"]:
        w(f"Warning: not in the index (check the names): {', '.join(s['unknown_files'])}")
    wins = sorted((r for r in rows if r["n"] in s["wins"]),
                  key=lambda r: (-(r["llavrag"]["found"] - r["one_pass"]["found"]), -len(r["expect"]), r["n"]))
    for r in wins[:chains]:
        w()
        w(f"Win {r['n']}: {r['question']}")
        for e, rk_l, rk_1 in zip(r["expect"], r["llavrag"]["ranks"], r["one_pass"]["ranks"]):
            hit = next((x for x in r["results"] if x["rank"] == rk_l), None) if rk_l else None
            if hit is None:
                w(f"  - {e}: not in llavRAG's top {k} either")
                continue
            before = (f"one pass: rank {rk_1}" if rk_1 else
                      f"one pass: p={hit['round0_p']:.3f}, rank {hit['round0_rank']}, outside its top {k}"
                      if hit.get("round0_p") is not None else "one pass: not in its pool")
            w(f"  - {e}: llavRAG rank {rk_l}, p={hit['p']:.3f}  ({before})")
            text = " ".join(hit["text"].split())
            w(textwrap.fill((text[:220].rsplit(" ", 1)[0] + " ...") if len(text) > 220 else text, 100,
                            initial_indent="      ",
                            subsequent_indent="      "))
    w()
    w("one pass = round 0 of the same run (hybrid search + the same judge, each passage judged against the question "
      "alone).")


def main(a) -> int:
    from . import config
    from .engine import Searcher
    questions = load_questions(a.questions)
    log = lambda i, n, row: print(f"  {i}/{n}  one pass {row['one_pass']['found']}/{len(row['expect'])}, "  # noqa: E731
                                  f"llavRAG {row['llavrag']['found']}/{len(row['expect'])}  ({row['seconds']:.1f} s)",
                                  file=sys.stderr, flush=True)
    s = Searcher(config.resolve_index(a.index), device=a.device, embed_device=a.embed_device, quiet=a.json,
                 judge=a.judge, judge_device=a.judge_device, judge_bits=a.judge_bits, embed_bits=a.embed_bits,
                 cpu_dtype=a.cpu_dtype, config_overrides={"top_k": a.top_k})
    try:
        rep = evaluate(s, questions, a.top_k, progress=None if a.json else log)
    finally:
        s.close()
    if a.json:
        print(json.dumps(rep, ensure_ascii=False))
    else:
        render(rep, a.index or config.resolve_index(None).name, a.chains)
    return 0
