"""llavrag command line: demo / doctor / index / search / pilot / mcp / download / info."""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

import logging
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)  # optional jieba (CJK) regex literals on Python 3.12+
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _common(p):
    p.add_argument("--index", help="index name (under ~/.llavrag/indexes) or directory; default: $LLAVRAG_INDEX or 'default'")
    p.add_argument("--device", default=None, help="auto | mlx | cuda | mps | cpu (default: $LLAVRAG_DEVICE or auto)")


def _placement(p, judge=True):
    if judge:
        p.add_argument("--judge-device", default=None, help="force the judge's device (mlx, cuda, mps, cpu)")
        p.add_argument("--judge-bits", type=int, choices=(16, 8), default=None,
                       help="16 = fp16 (exact parity; default when it fits), 8 = 8-bit")
    p.add_argument("--embed-bits", type=int, choices=(16, 8), default=None, help="embedder precision (default: auto)")
    p.add_argument("--cpu-dtype", choices=("float32", "bfloat16"), default=None,
                   help="dtype for a model placed on the CPU (default float32, bfloat16 when RAM is short)")


def _judges(p):
    p.add_argument("--judge", default=None,
                   help="judge backend: local (default) | local:DIR | https://URL of your own judge endpoint (http:// "
                        "only for localhost) | plugin:NAME")


def cmd_index(a):
    from . import config
    from .api import build_index
    index_dir = config.resolve_index(a.index)
    m = build_index(a.paths, a.index, device=a.device, passage_chars=a.passage_chars, embed_batch=a.embed_batch,
                    cjk=a.cjk, code=a.code, embed_device=a.embed_device, embed_bits=a.embed_bits, cpu_dtype=a.cpu_dtype,
                    follow_symlinks=a.follow_symlinks, max_file_mb=a.max_file_mb)
    rate = f", {m['embedded'] / m['embed_s']:.1f} passages/s embedded" if m["embedded"] and m["embed_s"] else ""
    print(f"indexed {len(m['files'])} files, {m['passages']} passages -> {index_dir} ({m['build_s']}s{rate})")
    if m["skipped"]:
        print(f"skipped {len(m['skipped'])} files (see {index_dir / 'llavrag-index.json'})")


def _print_results(res, full: bool, width: int = 100):
    print(f"\nQ: {res['question']}\n")
    for r in res["results"]:
        where = Path(r["source"]).name if r["source"] else "?"
        if r.get("page"):
            where += f" p.{r['page']}"
        if r.get("line"):
            where += f" line {r['line']}"
        print(f"{r['rank']:>2}. p={r['p']:.3f}  {r['title']}  [{where}]  (passage {r['passage_id']})")
        text = " ".join(r["text"].split())
        if not full and len(text) > 360:
            text = text[:360].rsplit(" ", 1)[0] + " ..."
        print(textwrap.indent(textwrap.fill(text, width - 6), "      "))
    sec = res["seconds"]
    tier = " (one search pass: round 0 only)" if res.get("tier") == "one-pass" else ""
    print(f"\n{res['judged_passages']} passages judged ({res['judgments']} judgments) in {res['wall_s']:.1f}s; "
          f"judge {sec['judge']:.1f}s, dense {sec['dense']:.1f}s{tier}")


def _where(r) -> str:
    where = Path(r["source"]).name if r.get("source") else "?"
    if r.get("page"):
        where += f" p.{r['page']}"
    return where


def _print_one_pass(res):
    """`--compare`: the round-0 ranking of the same run, marked against llavRAG's results."""
    mine = {r["passage_id"] for r in res["results"]}
    print(f"\nOne search pass (round 0 of the same run: the same judge, question alone), top {len(res['one_pass'])}:")
    for r in res["one_pass"]:
        print(f"{r['rank']:>2}. p={r['p']:.3f}  {r['title']}  [{_where(r)}]" + ("" if r["passage_id"] in mine else
                                                                             "   (not in llavRAG's list)"))
    gone = [r for r in res["results"] if r["passage_id"] not in {x["passage_id"] for x in res["one_pass"]}]
    for r in gone:
        print(f"    llavRAG adds: rank {r['rank']}, p={r['p']:.3f}  {r['title']}  [{_where(r)}]")


def cmd_search(a):
    from . import config
    from .engine import Searcher
    questions = list(a.question)
    if questions == ["-"]:
        questions = [line.strip() for line in sys.stdin if line.strip()]
    s = Searcher(config.resolve_index(a.index), device=a.device, embed_device=a.embed_device,
                 judge_batch=a.judge_batch, config_overrides={"top_k": a.top_k}, quiet=a.json, judge=a.judge,
                 judge_device=a.judge_device, judge_bits=a.judge_bits, embed_bits=a.embed_bits,
                 cpu_dtype=a.cpu_dtype)
    try:
        for q in questions:
            if a.one_pass:
                res = s.one_pass(q)
            elif a.compare:
                res = s.compare(q, log_states=a.log_states)
            else:
                res = s.search(q, log_states=a.log_states)
            if a.json:
                print(json.dumps(res, ensure_ascii=False))
                sys.stdout.flush()
            else:
                _print_results(res, a.full)
                if a.compare:
                    _print_one_pass(res)
    finally:
        s.close()


def cmd_mcp(a):
    from .mcp_server import serve
    serve(a)


def cmd_download(a):
    from . import weights
    kinds = ("judge", "embedder") if a.what == "all" else (a.what,)
    if a.source and len(kinds) != 1:
        raise SystemExit("--from needs one model: llavrag download judge|embedder --from DIR_OR_URL")
    progress = weights.Progress(0 if a.source else sum(weights.missing_bytes(k) for k in kinds))
    for k in kinds:
        print(k, weights.ensure(k, source=a.source, progress=progress))


def cmd_info(a):
    from . import __version__, backend, config, weights
    print(f"llavrag {__version__}")
    print(f"python {sys.version.split()[0]} on {sys.platform}")
    try:
        dev = backend.resolve(a.device or config.device())
        print(f"backend: {dev} ({backend.describe(dev)})")
    except SystemExit as e:
        print(f"backend: none ({e})")
    print(f"home: {config.home()}")
    for k in ("judge", "embedder"):
        m = weights.manifest(k)
        env = os.environ.get(f"LLAVRAG_{weights.KINDS[k]}_PATH")
        local = Path(env) if env else config.models_dir() / m["name"]
        ok = (local / "config.json").exists()
        print(f"{k}: {m['name']} -> {local} ({'present' if ok else 'not downloaded'})")
    try:
        from .placement import plan_index, plan_search, probe
        dev = backend.resolve(a.device or config.device())
        jp = os.environ.get("LLAVRAG_JUDGE_PATH") or config.models_dir() / weights.manifest("judge")["name"]
        ep = os.environ.get("LLAVRAG_EMBED_PATH") or config.models_dir() / weights.manifest("embedder")["name"]
        mem = probe(dev if dev in ("cuda", "mlx") else "cpu")
        print(f"memory: {mem.kind}, {mem.accel_free_gb:.1f} GB usable of {mem.accel_total_gb:.1f} GB; free RAM "
              f"{mem.ram_free_gb:.1f} GB")
        ps = plan_search(dev, jp, ep, mem=mem)
        print(f"search placement: {ps.describe()}" + "".join(f"\n  - {n}" for n in ps.notes))
        pi = plan_index(dev, ep, mem=mem)
        print(f"index placement: embedder {pi.embed_device} {'fp16' if pi.embed_bits == 16 else '8-bit'}")
    except SystemExit as e:
        print(f"placement: {e}")
    idx = config.resolve_index(a.index)
    mf = idx / "llavrag-index.json"
    if mf.exists():
        from .index import FORMAT
        m = json.loads(mf.read_text())
        old = "" if m.get("format", 2) >= FORMAT else " -- built by llavrag 0.2: run `llavrag index` again"
        print(f"index: {idx} ({len(m['files'])} files, {m['passages']} passages, built {m['created']}){old}")
    else:
        print(f"index: {idx} (not built)")


def cmd_pilot(a):
    from .pilot import main as pilot_main
    raise SystemExit(pilot_main(a))


def cmd_doctor(a):
    from .doctor import main as doctor_main
    raise SystemExit(doctor_main(a))


def cmd_demo(a):
    from .demo import main as demo_main
    raise SystemExit(demo_main(a))


def main(argv=None):
    p = argparse.ArgumentParser(prog="llavrag", description="Self-hosted multi-hop retrieval with an evidence judge.")
    p.add_argument("--version", action="version", version=f"llavrag {__import__('llavrag').__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    pdemo = sub.add_parser("demo", help="first run: check the machine, get the models, index the sample folder and "
                                        "answer a three-hop question (one search pass vs llavRAG, live)")
    _common(pdemo)
    pdemo.set_defaults(index="demo")
    pdemo.add_argument("--yes", "-y", action="store_true", help="continue even if `llavrag doctor` reports a problem")
    pdemo.add_argument("--verbose", action="store_true", help="show indexing and model-loading logs")
    pdemo.set_defaults(func=cmd_demo)
    ppil = sub.add_parser("pilot", help="score your own questions: one search pass vs llavRAG, against the files each "
                                         "answer needs (JSONL: {\"question\": ..., \"expect\": [file, ...]})")
    ppil.add_argument("questions", help="JSONL file, one {\"question\": str, \"expect\": [file names]} per line")
    _common(ppil)
    ppil.add_argument("-k", "--top-k", type=int, default=5, help="passages per question to look in (default 5)")
    ppil.add_argument("--json", action="store_true", help="print the report as one JSON object")
    ppil.add_argument("--chains", type=int, default=2, help="evidence chains to print for the biggest wins (default 2)")
    ppil.add_argument("--embed-device", default=None)
    _judges(ppil)
    _placement(ppil)
    ppil.set_defaults(func=cmd_pilot)
    pdoc = sub.add_parser("doctor", help="check this machine: Python, backend, memory, disk, models, network; "
                                         "verdict and expected time per question")
    pdoc.add_argument("--device", default=None, help="auto | mlx | cuda | mps | cpu (default: $LLAVRAG_DEVICE or auto)")
    pdoc.add_argument("--json", action="store_true", help="print the report as one JSON object")
    pdoc.add_argument("--offline", action="store_true", help="skip the huggingface.co checks")
    pdoc.set_defaults(func=cmd_doctor)
    pi = sub.add_parser("index", help="index a folder (PDF, DOCX, MD, TXT, HTML; JSONL passages)")
    pi.add_argument("paths", nargs="+")
    _common(pi)
    pi.add_argument("--embed-device", default=None, help="device for the embedder (default: same as --device)")
    pi.add_argument("--passage-chars", type=int, default=1200, help="maximum passage size in characters")
    pi.add_argument("--embed-batch", type=int, default=16)
    pi.add_argument("--cjk", choices=("bigram", "jieba"), default="bigram",
                    help="lexical tokens for Chinese/Japanese/Korean runs: character bigrams (default) or jieba words "
                         "(pip install 'llavrag[cjk]')")
    pi.add_argument("--code", action="store_true",
                    help="experimental: also index source code (.py .js .ts .go .rs .java .c .cpp .h .rb .php; .md as text)")
    pi.add_argument("--follow-symlinks", action="store_true",
                    help="follow symbolic links, also to files and folders outside the indexed folder (default: links "
                         "that leave the folder are skipped and listed under 'skipped')")
    pi.add_argument("--max-file-mb", type=float, default=None,
                    help="skip input files larger than this (default: $LLAVRAG_MAX_FILE_MB or 256)")
    _placement(pi, judge=False)
    pi.set_defaults(func=cmd_index)
    ps = sub.add_parser("search", help="search the index; prints passages with probabilities and sources")
    ps.add_argument("question", nargs="+", help="one or more questions ('-' = one per line on stdin)")
    _common(ps)
    ps.add_argument("-k", "--top-k", type=int, default=10)
    ps.add_argument("--json", action="store_true", help="one JSON object per question on stdout")
    ps.add_argument("--full", action="store_true", help="print whole passages")
    ps.add_argument("--embed-device", default=None)
    ps.add_argument("--judge-batch", type=int, default=None, help="sequences per judge forward pass (default 8)")
    ps.add_argument("--log-states", action="store_true",
                    help="with --json: add every judge state with the passages judged under it and their probabilities")
    mode = ps.add_mutually_exclusive_group()
    mode.add_argument("--one-pass", action="store_true",
                      help="baseline: round 0 only (hybrid search scored by the same judge against the question alone, "
                           "as in search-once-and-rerank); about a third of the judge calls")
    mode.add_argument("--compare", action="store_true",
                      help="full search plus the round-0 ranking of the same run (JSON: 'one_pass'): one pass vs "
                           "llavRAG from one run")
    _judges(ps)
    _placement(ps)
    ps.set_defaults(func=cmd_search)
    pm = sub.add_parser("mcp", help="run the stdio MCP server (tools: search, get_passage, list_sources)")
    _common(pm)
    pm.add_argument("--embed-device", default=None)
    pm.add_argument("--lazy", action="store_true", help="load the models on the first search, not at start-up")
    _judges(pm)
    _placement(pm)
    pm.set_defaults(func=cmd_mcp)
    pd = sub.add_parser("download", help="download the model weights now (resumable, sha256-checked)")
    pd.add_argument("what", nargs="?", default="all", choices=("all", "judge", "embedder"))
    pd.add_argument("--from", dest="source", default=None, metavar="DIR_OR_URL",
                    help="take the files from a local directory (or another base URL) instead of the manifest URL; "
                         "sha256 is still checked")
    pd.set_defaults(func=cmd_download)
    pinfo = sub.add_parser("info", help="show backend, weights and index status")
    _common(pinfo)
    pinfo.set_defaults(func=cmd_info)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
