"""Searcher: an opened index + the judge + the embedder, ready to answer questions (CLI, MCP and Python API share it)."""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

from . import backend, config, weights
from .search import default_config, run_question


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


def _dev(value: str | None) -> str | None:
    if not value or value == "auto":
        return None
    if value == "swap":
        return "swap"
    return backend.resolve(value)


class Searcher:
    """Load once, search many times.

        from llavrag import Searcher
        s = Searcher("~/.llavrag/indexes/default")          # or an index name: Searcher.open("default")
        res = s.search("Who approves travel for the team that runs Project Kestrel?", top_k=5)
        for r in res["results"]: print(r["p"], r["title"], r["source"])
    """

    def __init__(self, index_dir: Path | str, *, device: str | None = None, embed_device: str | None = None,
                 judge_batch: int | None = None, config_overrides: dict | None = None, quiet: bool = False,
                 judge: str | None = None, defer_index: bool = False,
                 judge_device: str | None = None, judge_bits: int | None = None, embed_bits: int | None = None,
                 cpu_dtype: str | None = None):
        import os
        from .embed import Embedder
        from .judges import judge_label, make_judge
        from .placement import plan_search
        index_dir = Path(index_dir).expanduser()
        self.cfg = default_config(**(config_overrides or {}))
        self.device = backend.resolve(device or config.device())
        t = time.time()
        self.index_dir, self.index, self.dense = index_dir, None, None
        if not (index_dir / "llavrag-index.json").exists():
            raise SystemExit(f"no llavRAG index at {index_dir}; run `llavrag index <folder>` first")
        embed_path = weights.ensure("embedder", quiet)
        spec = (judge or os.environ.get("LLAVRAG_JUDGE") or "local").strip()
        local = spec == "local" or spec.startswith("local:")
        judge_path = (spec.split(":", 1)[1] if spec.startswith("local:") else str(weights.ensure("judge", quiet))) \
            if local else None
        self.plan = plan_search(self.device, judge_path, embed_path, judge_device=_dev(judge_device) if local else "-",
                                embed_device=_dev(embed_device), judge_bits=judge_bits, embed_bits=embed_bits,
                                cpu_dtype=cpu_dtype, judge_batch=judge_batch)
        if not quiet:
            log(f"placement: {self.plan.describe()}" + "".join(f"\n  - {n}" for n in self.plan.notes))
        self.judge = make_judge(f"local:{judge_path}" if local else spec, self.plan.judge_device,
                                batch=judge_batch or self.plan.judge_batch,
                                options={"quiet": quiet, "bits": self.plan.judge_bits, "cpu_dtype": self.plan.cpu_dtype})
        swap = self.plan.embed_device == "swap"
        engine = getattr(self.judge, "engine", None)
        self.embedder = Embedder(embed_path, self.device if swap else self.plan.embed_device,
                                 bits=self.plan.embed_bits if self.plan.embed_bits < 16 else None,
                                 cpu_dtype=self.plan.cpu_dtype, swap=swap,
                                 before_load=engine.offload if (swap and engine is not None) else None)
        if swap and engine is not None:
            engine.before_reload = self.embedder.release
        if not defer_index:
            self.open_index()
        self.load_s = time.time() - t
        if not quiet:
            log(f"ready in {self.load_s:.1f}s: index {index_dir}, judge {judge_label(self.judge)}"
                + f", embedder [{self.embedder.label}]")

    @classmethod
    def open(cls, name: str | None = None, **kw) -> "Searcher":
        """Open an index by name (under ~/.llavrag/indexes) or path; default $LLAVRAG_INDEX or 'default'."""
        return cls(config.resolve_index(name), **kw)

    def open_index(self):
        if self.index is None:
            from .embed import DenseSearch
            from .index import Index
            self.index = Index(self.index_dir, title_weight=self.cfg.title_weight)
            self.dense = DenseSearch(self.embedder, self.index.vectors)
        return self.index

    def search(self, question: str, top_k: int | None = None, log_states: bool = False) -> dict:
        self.open_index()
        cfg = self.cfg if not top_k or top_k == self.cfg.top_k else replace(self.cfg, top_k=int(top_k))
        return run_question(self.index, self.judge, self.dense, question.strip(), cfg, log_states=log_states)

    def one_pass(self, question: str, top_k: int | None = None) -> dict:
        """Round 0 only (one search pass scored by the same judge against the question alone); llavrag.onepass."""
        from .onepass import run_one_pass
        self.open_index()
        cfg = self.cfg if not top_k or top_k == self.cfg.top_k else replace(self.cfg, top_k=int(top_k))
        return run_one_pass(self.index, self.judge, self.dense, question.strip(), cfg)

    def compare(self, question: str, top_k: int | None = None, log_states: bool = False) -> dict:
        """A full search plus, under "one_pass", the round-0 ranking of the same run (one pass vs llavRAG, one run)."""
        from .onepass import from_full_run
        res = self.search(question, top_k=top_k, log_states=True)
        res["one_pass"] = from_full_run(res, self.index, top_k or self.cfg.top_k)
        if not log_states:
            for key in ("states", "window", "trace"):
                res.pop(key, None)
        return res

    def close(self):
        if self.judge is not None and callable(getattr(self.judge, "close", None)):
            self.judge.close()
        if self.index is not None:
            self.index.close()
