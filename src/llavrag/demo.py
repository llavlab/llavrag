"""`llavrag demo`: the first run in one command.

  1. `llavrag doctor` (stops with the fixes if the machine is not ready; --yes continues anyway);
  2. the two models, if missing (the pinned, sha256-checked download of `llavrag download`; resumable, progress + ETA);
  3. indexes the sample folder that ships with the package (five files of a fictional company);
  4. asks a question whose answer needs three facts from three different files, and prints the evidence chain llavRAG
     found, then a side-by-side on the same question: one search pass (round 0 of the same run: hybrid search scored by
     the same judge against the question alone) vs llavRAG following the evidence. Both sides are computed live from
     this run's judge decisions; nothing is hard-coded except which three passages hold the needed facts.
Ends with the next steps: index your own folder, and the one-liners that give an agent the search tools."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import textwrap
import time
from pathlib import Path

from . import config, weights

K = 3  # passages compared: the question needs three facts
SHOWCASE = {
    "question": "Who approves international travel for the team that runs Project Kestrel?",
    # the passages that state the needed facts, in the order a reader chains them; "why" is printed next to each
    "facts": [
        {"file": "projects.txt", "contains": "run by the Motion Control team",
         "why": "names the team that runs Kestrel: Motion Control",
         "alone": "it does not say who approves travel"},
        {"file": "org-chart.docx", "contains": "led by director Tomas Lindqvist",
         "why": "names Motion Control's director: Tomas Lindqvist (Engineering)",
         "alone": "it never mentions Project Kestrel or travel"},
        {"file": "travel-policy.md", "contains": "International travel is approved by the director",
         "why": "says who approves: the director of the team's department",
         "alone": "it never mentions Project Kestrel or a team by name"},
    ],
    "answer": "Tomas Lindqvist, director of the Engineering department.",
}
WIDTH = 100


def sample_dir() -> Path:
    """The sample folder: package data in an installed wheel, examples/docs in a source checkout."""
    here = Path(__file__).resolve().parent
    for cand in (here / "examples" / "docs", here.parents[1] / "examples" / "docs"):
        if (cand / "projects.txt").is_file():
            return cand
    raise SystemExit("the sample folder is missing from this installation (expected llavrag/examples/docs); "
                     "reinstall llavrag")


def _norm(text: str) -> str:
    return " ".join((text or "").split()).lower()


def match_facts(passages: list[dict], facts: list[dict]) -> list[int | None]:
    """For each fact, the 0-based position of the passage that states it (by file name + phrase), or None."""
    out = []
    for f in facts:
        hit = None
        for i, r in enumerate(passages):
            if Path(r.get("source") or "").name == f["file"] and _norm(f["contains"]) in _norm(r.get("text")):
                hit = i
                break
        out.append(hit)
    return out


def judged_p(res: dict, passage_id: int) -> dict[int, float]:
    """Round -> p for one passage, from the logged judge states."""
    out = {}
    for st in res.get("states") or []:
        for pid, _row, p in st["judged"]:
            if pid == passage_id:
                out[st["round"]] = p
    return out


def _name(r: dict) -> str:
    return Path(r.get("source") or "?").name


def _label(r: dict) -> str:
    """File name, plus the section for a file split into several passages (travel-policy.md / Approvals)."""
    title = r.get("title") or ""
    return _name(r) + (f" / {title.rsplit(' / ', 1)[1]}" if " / " in title else "")


def _is_ephemeral() -> bool:
    """Running from `uvx` (a temporary environment in uv's cache), not an installed tool or venv."""
    return any(s in sys.prefix for s in ("archive-v", "/builds-v", "\\builds-v"))


def _exe() -> str:
    found = shutil.which("llavrag")
    if found:
        return found
    argv0 = Path(sys.argv[0])
    return str(argv0.resolve()) if argv0.name.startswith("llavrag") and argv0.exists() else "llavrag"


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent + "  ")


def next_steps(index_name: str = "mydocs") -> list[str]:
    exe = _exe()
    on_path = shutil.which("llavrag") is not None and not _is_ephemeral()
    cmd = "llavrag" if on_path else exe
    snippet = json.dumps({"mcpServers": {"llavrag": {"command": exe, "args": ["mcp", "--index", index_name]}}})
    lines = ["Next steps"]
    if _is_ephemeral():
        lines += ["  0. You ran the demo from a temporary environment (uvx). Install llavRAG to keep it:",
                  "       uv tool install llavrag"]
        cmd, snippet = "llavrag", snippet.replace(json.dumps(exe), '"llavrag"')
    lines += [
        "  1. Index your own folder (PDF, Word, Markdown, HTML, text) and ask it something:",
        f"       {cmd} index ~/path/to/folder --index {index_name}",
        f"       {cmd} search --index {index_name} \"your question\"",
        "  2. Give your agent the search tools (MCP server: search, get_passage, list_sources):",
        f"       Claude Code:  claude mcp add llavrag -- {cmd} mcp --index {index_name}",
        f"       Codex CLI:    codex mcp add llavrag -- {cmd} mcp --index {index_name}",
        "       Cursor (.cursor/mcp.json), Claude Desktop and other MCP clients:",
        f"         {snippet}",
        "  3. Or add the Agent Skill (Claude Code):",
        "       /plugin marketplace add llavlab/llavrag",
        "       /plugin install llav-skills@llav",
        "  Docs: https://github.com/llavlab/llavrag",
    ]
    return lines


def main(a) -> int:
    from . import doctor
    w = lambda s="": print(s, flush=True)  # noqa: E731
    t_start = time.time()
    index_name = a.index or "demo"
    w("llavRAG demo: a sample folder, and a question whose three facts sit in three different files.")
    w()

    # 1. doctor
    w("[1/4] Checking this machine (llavrag doctor)")
    rep = doctor.collect(device=a.device)
    for c in rep["checks"]:
        if c["status"] in ("warn", "fail"):
            w(f"      {c['status']}: {c['name']}: {c['detail']}")
            if c["fix"]:
                w(f"            -> {c['fix']}")
    mem = f", {rep['memory_gb']:.0f} GB" if rep.get("memory_gb") else ""
    w(f"      {rep['verdict']}: {rep['chip']}{mem}, backend {rep['backend']}"
      + (f"; {rep['placement']}" if rep.get("placement") else ""))
    if not rep["ready"] and not getattr(a, "yes", False):
        w()
        doctor.render(rep)
        w("\nFix the problems above and run `llavrag demo` again (or `llavrag demo --yes` to try anyway).")
        return 1

    # 2. models
    missing = {k: weights.missing_bytes(k) for k in ("embedder", "judge")}
    total = sum(missing.values())
    if total:
        d = rep.get("download") or {}
        eta = f", about {max(1, round(d['minutes']))} min at {d['mbps']:.0f} MB/s" if d.get("minutes") else ""
        w(f"[2/4] Downloading the two models once: {total / 1e9:.1f} GB{eta}")
        w(f"      to {config.models_dir()} (pinned to one commit, sha256-checked; if it stops, run again to resume)")
        progress = weights.Progress(total)
        t = time.time()
        for k in ("embedder", "judge"):
            if missing[k]:
                weights.ensure(k, progress=progress)
        w(f"      done in {time.time() - t:.0f} s")
    else:
        w("[2/4] Models: llav 4B (judge) and Qwen3-Embedding-4B (embedder) already on disk")

    # 3. index the sample folder
    src = sample_dir()
    files = sorted(p.name for p in src.iterdir() if p.is_file() and not p.name.startswith("."))
    w(f"[3/4] Indexing the sample folder ({len(files)} files of a fictional company)")
    w(f"      {', '.join(files)}")
    from .api import build_index
    t = time.time()
    buf = io.StringIO()
    try:
        with (contextlib.nullcontext() if a.verbose else contextlib.redirect_stderr(buf)):
            m = build_index([src], index_name, device=a.device, quiet=not a.verbose)
    except BaseException:
        sys.stderr.write(buf.getvalue())
        raise
    w(f"      {len(m['files'])} files, {m['passages']} passages in {time.time() - t:.1f} s "
      f"(index '{index_name}': {doctor._short(config.resolve_index(index_name))})")

    # 4. the showcase question
    q, facts = SHOWCASE["question"], SHOWCASE["facts"]
    w("[4/4] Loading the judge and the embedder, then searching")
    from .engine import Searcher
    from .onepass import from_full_run
    t = time.time()
    buf = io.StringIO()
    try:
        with (contextlib.nullcontext() if a.verbose else contextlib.redirect_stderr(buf)):
            s = Searcher(config.resolve_index(index_name), device=a.device, quiet=not a.verbose,
                         config_overrides={"top_k": K})
    except BaseException:
        sys.stderr.write(buf.getvalue())
        raise
    load_s = time.time() - t
    try:
        res = s.search(q, log_states=True)
        top1, all1 = from_full_run(res, s.index, K), from_full_run(res, s.index, 10 ** 9)
        evidence = {st["round"]: list(dict.fromkeys(_name(s.index.describe(e)) for e in st.get("evidence") or []))
                    for st in res["states"]}
    finally:
        s.close()
    n_passages = m["passages"]
    w(f"      models loaded in {load_s:.1f} s; search took {res['wall_s']:.1f} s "
      f"({res['judgments']} judge decisions over 3 rounds)")
    w()
    w(f"Q: {q}")
    w()

    got = match_facts(res["results"], facts)
    w(f"Evidence chain: llavRAG's top {K} of {n_passages} passages, in the order the facts connect")
    for i, (f, pos) in enumerate(zip(facts, got), 1):
        if pos is None:
            w(f"  {i}. {f['file']:<20} NOT in the top {K}: {f['why']}")
            continue
        r = res["results"][pos]
        w(f"  {i}. {_name(r):<20} p={r['p']:.3f}  {f['why']}")
    for r in [r for i, r in enumerate(res["results"]) if i not in got]:
        w(f"  -  {_label(r):<20} p={r['p']:.3f}  (rank {r['rank']}; not one of the three facts)")
    if all(x is not None for x in got):
        w(f"  => Answer, from these passages: {SHOWCASE['answer']}")
        w("     (llavRAG returns the evidence with sources; you or your language model write the answer.)")
    w()

    one = match_facts(top1, facts)
    n_l, n_1 = sum(x is not None for x in got), sum(x is not None for x in one)
    w(f"One search pass on the same question, top {K} (round 0 of the same run: hybrid search + the same")
    w("judge, each passage judged against the question alone):")
    for r in top1:
        hop = next((i + 1 for i in range(len(facts)) if one[i] == r["rank"] - 1), None)
        mark = f"fact {hop}" if hop else ""
        w(f"  {r['rank']}. {_label(r):<30} p={r['p']:.3f}  {mark}".rstrip())
    word = {0: "none", 1: "1", 2: "2", 3: "all 3"}
    if n_l > n_1:
        w(f"  => One pass found {word.get(n_1, n_1)} of the {len(facts)} facts; llavRAG found {word.get(n_l, n_l)}.")
    elif n_l == n_1:
        w(f"  => On this run, one pass and llavRAG both found {word.get(n_l, n_l)} of the {len(facts)} facts in their "
          f"top {K}.")
    else:
        w(f"  => On this run, one pass found {n_1} of the {len(facts)} facts and llavRAG {n_l}.")
    for f, pos_l, pos_1 in zip(facts, got, one):
        if pos_l is None or pos_1 is not None:
            continue
        r = res["results"][pos_l]
        hist = judged_p(res, r["passage_id"])
        rank0 = next((x["rank"] for x in all1 if x["passage_id"] == r["passage_id"]), None)
        why = (f"Why: judged against the question alone, {f['file']} got p={hist.get(0, float('nan')):.3f}"
               + (f" (rank {rank0} of {len(all1)})" if rank0 else "") + f": {f.get('alone', 'on its own it does not answer')}.")
        later = [(rd, p) for rd, p in sorted(hist.items()) if rd > 0]
        if later:
            rd, p = later[-1]
            ev = [e for e in evidence.get(rd, []) if e != f["file"]]
            shown = ", ".join(ev[:3]) + (", ..." if len(ev) > 3 else "")
            why += (f" In round {rd} the judge read it again with the evidence found so far ({shown}): p={p:.3f}"
                    + (f"; final p={r['p']:.3f}" if abs(r["p"] - p) > 5e-4 else "") + ".")
        w(_wrap(why, "  "))
    if n_l == n_1 and n_l == len(facts):
        w(_wrap("On a small folder one pass can see every passage. On larger ones a later hop is often not in the "
                "first search's pool at all (paper's multi-hop test set: R@10 95.0 for llavRAG vs 83.9 for one pass "
                "with the same judge, at about 3x the judge calls).", "  "))
    w()
    w(f"First result in {time.time() - t_start:.0f} s from the start of `llavrag demo`"
      + (" (models were already on disk)" if not total else "") + ".")
    w()
    for line in next_steps():
        w(line)
    return 0
