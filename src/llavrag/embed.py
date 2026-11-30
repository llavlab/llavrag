"""Dense retrieval with Qwen3-Embedding-4B (Apache-2.0): last-token pooling, L2-normalised, max 512 tokens, query
instructions as in the llavRAG dense server (dense/embed_lib.py). Corpus rows are embedded as "title\\ntext".

Backends: torch (cuda / mps / cpu; byte-for-byte the reference recipe: left padding + attention mask, fp16 on GPU) and
mlx (Apple GPU; right padding + causal attention + gather of the last real token = the same vector up to fp16 rounding)."""
from __future__ import annotations

import time

import numpy as np

from .textsafe import control_pattern, strip_control

TASKS = {
    "question": "Given a multi-hop question, retrieve Wikipedia passages that provide facts needed to answer it",
    "nexthop": "Given a multi-hop question and a passage already found, retrieve the Wikipedia passage with the next fact needed to answer the question",
}
MAX_LEN = 512


def doc_text(row: dict) -> str:
    return f"{row['title'].strip()}\n{row['text']}"


class TorchEmbedder:
    def __init__(self, path, device, bits=None, cpu_dtype="float32"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from .backend import cuda_setup, has_accelerate
        self.torch, self.device = torch, device
        dtype = torch.float16 if device in ("cuda", "mps") else getattr(torch, cpu_dtype)
        if device == "cuda":
            cuda_setup()
        self.tok = AutoTokenizer.from_pretrained(str(path), padding_side="left")
        if bits == 8:
            if device != "cuda":
                raise SystemExit("8-bit on PyTorch needs CUDA (bitsandbytes); use --embed-bits 16")
            from transformers import BitsAndBytesConfig
            self.model = AutoModel.from_pretrained(str(path), dtype=torch.float16, device_map={"": 0},
                                                   quantization_config=BitsAndBytesConfig(load_in_8bit=True)).eval()
        elif device == "cuda" and has_accelerate():
            self.model = AutoModel.from_pretrained(str(path), dtype=dtype, device_map={"": 0}).eval()
        else:
            self.model = AutoModel.from_pretrained(str(path), dtype=dtype).to(device).eval()
        self.label = f"torch {device} {str(dtype).replace('torch.', '')}" + (" 8-bit" if bits == 8 else "")
        self.ctrl = control_pattern(self.tok)

    def embed(self, texts, batch=32):
        torch = self.torch
        texts = [strip_control(t, self.ctrl) for t in texts]  # untrusted text: no control tokens (llavrag.textsafe)
        out = []
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # length-sorted batches = less padding
        with torch.inference_mode():
            for s in range(0, len(texts), batch):
                idx = order[s:s + batch]
                enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LEN,
                               return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state[:, -1]  # left padding: last position = last real token (EOS)
                h = torch.nn.functional.normalize(h.float(), dim=-1)
                out.append((idx, h.cpu().numpy()))
        vecs = np.zeros((len(texts), out[0][1].shape[1]), dtype=np.float32)
        for idx, v in out:
            vecs[idx] = v
        return vecs


class MLXEmbedder:
    def __init__(self, path, cpu=False, bits=None):
        import json
        from pathlib import Path
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.models import qwen3
        from transformers import AutoTokenizer
        self.mx = mx
        if cpu:
            mx.set_default_device(mx.cpu)
        mx.set_cache_limit(4 * 2**30)
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        args = qwen3.ModelArgs.from_dict(cfg)
        self.model = qwen3.Qwen3Model(args)
        weights = {}
        for f in sorted(path.glob("*.safetensors")):
            weights.update(mx.load(str(f)))  # lazy: nothing is read until evaluated
        weights = {k.removeprefix("model."): v for k, v in weights.items() if not k.startswith("lm_head")}
        self.model.load_weights(list(weights.items()), strict=True)
        del weights  # drop the source references so quantization can free each fp16 block
        self.model.set_dtype(mx.float16)
        if bits:
            from .judge import mlx_quantize_layers
            mlx_quantize_layers(mx, self.model.layers, bits)
        mx.eval(self.model.parameters())
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.ctrl = control_pattern(self.tok)
        self.label = f"mlx {mx.__version__} float16{f' {bits}-bit' if bits else ''}{' cpu' if cpu else ''}"
        del nn

    def embed(self, texts, batch=32):
        mx = self.mx
        texts = [strip_control(t, self.ctrl) for t in texts]  # untrusted text: no control tokens (llavrag.textsafe)
        ids = self.tok(list(texts), truncation=True, max_length=MAX_LEN)["input_ids"]
        vecs = np.zeros((len(texts), self.model.args.hidden_size if hasattr(self.model, "args") else 2560), np.float32)
        order = sorted(range(len(texts)), key=lambda i: -len(ids[i]))
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            chunk = [ids[i] for i in idx]
            L = max(len(x) for x in chunk)
            arr = mx.array([x + [0] * (L - len(x)) for x in chunk])
            h = self.model(arr)[mx.arange(len(chunk)), mx.array([len(x) - 1 for x in chunk])].astype(mx.float32)
            h = h / mx.linalg.norm(h, axis=-1, keepdims=True)
            mx.eval(h)
            vecs[idx] = np.array(h)
        mx.clear_cache()
        return vecs


class Embedder:
    """All model calls run on one dedicated thread (MLX streams are per thread), whichever thread asks.

    swap=True: the model is not kept resident. The first query batch calls `before_load` (the search engine unloads the
    judge there) and loads the embedder; it stays loaded until the judge reloads, which first calls release(). Same
    weights and dtype as the resident path, so the vectors are identical; it costs two model loads per question."""

    def __init__(self, path, device: str, bits: int | None = None, cpu_dtype: str = "float32", swap: bool = False,
                 before_load=None):
        from concurrent.futures import ThreadPoolExecutor
        t = time.time()
        self.device, self.bits, self.swap, self.before_load = device, bits, swap, before_load
        self.exec = ThreadPoolExecutor(1, thread_name_prefix="llavrag-embed")
        if device in ("mlx", "mlx-cpu"):
            self._make = lambda: MLXEmbedder(path, device == "mlx-cpu", bits)  # noqa: E731
        else:
            self._make = lambda: TorchEmbedder(path, device, bits, cpu_dtype)  # noqa: E731
        self.impl = None if swap else self.exec.submit(self._make).result()
        self.loads = 0 if swap else 1
        kind = {"mlx": "mlx", "mlx-cpu": "mlx cpu"}.get(device, f"torch {device}")
        self.label = (f"{kind} {'8-bit' if bits else 'fp16'}, loaded per query batch (swap)" if swap else self.impl.label)
        self.load_s = time.time() - t

    def _run(self, texts, batch):
        if self.impl is None:  # swap mode: take the accelerator (the judge unloads), stay loaded until release()
            if self.before_load:
                self.before_load()
            self.impl = self._make()
            self.loads += 1
        return self.impl.embed(texts, batch)

    def release(self):
        """Swap mode: free the embedder (called by the judge before it reloads)."""
        if self.swap and self.impl is not None:
            self.exec.submit(self._release).result()

    def _release(self):
        self.impl = None
        from .judge import free_accelerator
        free_accelerator(self.device)

    def documents(self, rows: list[dict], batch=32) -> np.ndarray:
        return self.exec.submit(self._run, [doc_text(r) for r in rows], batch).result()

    def queries(self, texts: list[str], task="question") -> np.ndarray:
        return self.exec.submit(self._run, [f"Instruct: {TASKS.get(task, task)}\nQuery:{t}" for t in texts], 16).result()


class DenseSearch:
    """In-process twin of dense_server.py's POST /search: queries grouped by task, cosine against the corpus vectors,
    top (k + |exclude|), excluded corpus indices removed, first k kept. Results: [[corpus index, cosine], ...]."""

    def __init__(self, embedder: Embedder, vectors: np.ndarray):
        self.embedder = embedder
        self.D = vectors.astype(np.float32)

    def search(self, queries: list[dict], k: int, exclude, stats: dict | None = None) -> list[list]:
        from .judge import add_stage
        started = time.perf_counter()
        ex = set(exclude or [])
        out = [None] * len(queries)
        by_task: dict[str, list[int]] = {}
        for i, q in enumerate(queries):
            by_task.setdefault(q.get("task", "question"), []).append(i)
        n = self.D.shape[0]
        for task, idx in by_task.items():
            V = self.embedder.queries([queries[i]["text"] for i in idx], task)
            S = V @ self.D.T
            top = min(n, k + len(ex))
            for row, i in enumerate(idx):
                part = np.argpartition(-S[row], top - 1)[:top] if top < n else np.arange(n)
                part = part[np.lexsort((part, -S[row][part]))]
                out[i] = [[int(j), round(float(S[row][j]), 5)] for j in part if int(j) not in ex][:k]
        add_stage(stats, "dense", requests=1, seconds=time.perf_counter() - started)
        return out
