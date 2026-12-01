"""The 4B evidence judge, in process. Request semantics are those of the llavRAG 4B judge server (MLX and CUDA builds):
one decision request = one state + up to 200 candidate questions; prompt, 2048-token truncation, P(yes) = softmax
over the (no, yes) logits at the last position, prefix cache (the token prefix shared by every candidate of a request
runs once), Platt scaling per question type (calib.json: round0 = question-only state, rounds = state with evidence).

Backends
  mlx        Apple Silicon (mlx-lm load, fp16 weights) -- same code path as server4b.py --backend mlx
  cuda       PyTorch on NVIDIA (fp16 weights, optional fp16 accumulation) -- same math as server4b_cuda.py
  mps / cpu  PyTorch on the Apple GPU / on the CPU (float32; CPU is for tiny tests only)

Swapping the weights: any directory with an HF Qwen3 causal-LM checkpoint (the judge fine-tuned from
Qwen3-Reranker-4B) plus calib.json works; nothing here depends on one particular checkpoint."""
from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .textsafe import control_pattern, strip_control

SYSTEM = "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
INSTRUCT = "Given a multi-hop question, judge whether the passage states a fact that is necessary to answer it (including a fact that identifies an intermediate entity in the answer chain)."
GENERAL_INSTRUCT = "Given a yes/no question about the Document, judge whether the correct answer is yes."
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PREFIX = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n"
MIN_SHARED = 16  # shorter common prefixes are not worth a cache


def _platt(p, ab):
    p = min(max(p, 1e-6), 1 - 1e-6)
    z = ab[0] * math.log(p / (1 - p)) + ab[1]
    return 1 / (1 + math.exp(-z))


def build_query(st: dict) -> str:  # server.py build_query, style "v1"
    q = str(st.get("original_question") or st.get("question") or "")
    sq = st.get("sub_questions") or []
    if sq:
        q += "\nSub-questions: " + " | ".join(f"{i}) {s}" for i, s in enumerate(sq, 1))
    ev = st.get("previously_retrieved_evidence") or []
    if ev:
        parts = []
        for e in ev[:10]:
            if isinstance(e, dict):  # title and passage each capped at 300 characters
                parts.append(f"{str(e.get('title') or '')[:300]}: {str(e.get('passage') or e.get('content') or '')[:300]}")
            else:
                parts.append(f"{str(e)[:300]}")
        q += "\nAlready retrieved evidence (context only): " + " || ".join(parts)
    return q


# ------------------------------------------------------------------------------------------- backends


def mlx_quantize_layers(mx, layers, bits: int, group_size: int = 64):
    """Quantize the Linear layers of each transformer block to `bits` (affine, group 64) one block at a time, so the
    fp16 copy of only one block is resident at once. Embeddings and norms stay fp16 (the judge reads its yes/no
    readout from the tied embedding rows)."""
    import mlx.nn as nn
    for layer in layers:
        nn.quantize(layer, group_size=group_size, bits=bits, class_predicate=lambda _p, m: isinstance(m, nn.Linear))
        mx.eval(layer.parameters())
        mx.clear_cache()


class MLXBackend:
    def __init__(self, path, batch, dtype="float16", cpu=False, bits=None):
        import mlx.core as mx
        from mlx_lm.utils import load
        self.mx, self.batch = mx, batch
        if cpu:
            mx.set_default_device(mx.cpu)
        mx.set_cache_limit(2 * 2**30 if bits else 4 * 2**30)  # keep MLX's buffer cache bounded
        self.model, self.tok = load(str(path), lazy=True)
        if dtype == "float16":  # fp16 = the served numerics
            self.model.set_dtype(mx.float16)
        if bits:
            mlx_quantize_layers(mx, self.model.model.layers, bits)
        mx.eval(self.model.parameters())
        self.inner = self.model.model
        yes = self.tok.encode("yes", add_special_tokens=False)[0]
        no = self.tok.encode("no", add_special_tokens=False)[0]
        w = self.inner.embed_tokens.weight if getattr(self.model.args, "tie_word_embeddings", False) else self.model.lm_head.weight
        self.head = w[mx.array([no, yes])]
        self.label = f"mlx {mx.__version__} {self.head.dtype}{f' {bits}-bit' if bits else ''}{' cpu' if cpu else ''}"

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def _readout(self, h):
        mx = self.mx
        two = (h @ self.head.T).astype(mx.float32)
        p = mx.softmax(two, axis=1)[:, 1]
        mx.eval(p)
        return p.tolist()

    def score_plain(self, seqs):
        mx = self.mx
        out = [0.0] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            chunk = [seqs[i] for i in idx]
            L = max(len(x) for x in chunk)
            arr = mx.array([x + [0] * (L - len(x)) for x in chunk])
            h = self.inner(arr)[mx.arange(len(chunk)), mx.array([len(x) - 1 for x in chunk])]
            for i, v in zip(idx, self._readout(h)):
                out[i] = v
        mx.clear_cache()
        return out

    def score_prefix(self, prefix, suffixes):
        mx = self.mx
        from mlx_lm.models.cache import KVCache, make_prompt_cache
        pre = make_prompt_cache(self.model)
        self.inner(mx.array([prefix]), cache=pre)
        kv = [(c.keys[..., :c.offset, :], c.values[..., :c.offset, :]) for c in pre]
        mx.eval(kv)
        P = len(prefix)
        out = [0.0] * len(suffixes)
        order = sorted(range(len(suffixes)), key=lambda i: len(suffixes[i]))
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            chunk = [suffixes[i] for i in idx]
            B, L = len(chunk), max(len(x) for x in chunk)
            caches = []
            for k, v in kv:
                c = KVCache()
                c.keys = mx.repeat(k, B, axis=0)
                c.values = mx.repeat(v, B, axis=0)
                c.offset = P
                caches.append(c)
            arr = mx.array([x + [0] * (L - len(x)) for x in chunk])
            h = self.inner(arr, cache=caches)[mx.arange(B), mx.array([len(x) - 1 for x in chunk])]
            for i, v in zip(idx, self._readout(h)):
                out[i] = v
            del caches
        mx.clear_cache()
        return out


class TorchBackend:
    """Prefix-shared forward on torch (the research trainer's math): prefix K/V once per request, suffix batches attend
    to it and causally to themselves; readout = (no, yes) rows of the tied lm_head at the last real position."""

    def __init__(self, path, batch, device, fp16_acc=True, bits=None, cpu_dtype="float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from .backend import cuda_setup, has_accelerate
        self.torch, self.batch, self.device = torch, batch, device
        dtype = torch.float16 if device in ("cuda", "mps") else getattr(torch, cpu_dtype)
        if device == "cuda":
            cuda_setup()
        if device == "cuda" and fp16_acc and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
        self.tok = AutoTokenizer.from_pretrained(str(path))
        if bits == 8:
            if device != "cuda":
                raise SystemExit("8-bit on PyTorch needs CUDA (bitsandbytes); use --judge-bits 16 or the mlx backend")
            from transformers import BitsAndBytesConfig
            self.model = AutoModelForCausalLM.from_pretrained(
                str(path), dtype=torch.float16, device_map={"": 0},
                quantization_config=BitsAndBytesConfig(load_in_8bit=True)).eval()  # lm_head (tied) stays fp16
        elif device == "cuda" and has_accelerate():  # straight to the GPU in fp16 (= bf16 cast to fp16, as served)
            self.model = AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype, device_map={"": 0}).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16)
            self.model = model.to(dtype).to(device).eval()
        yes = self.tok.encode("yes", add_special_tokens=False)[0]
        no = self.tok.encode("no", add_special_tokens=False)[0]
        self.head_ids = (no, yes)
        self.label = f"torch {torch.__version__} {device} {str(dtype).replace('torch.', '')}" + \
            (" 8-bit" if bits == 8 else "") + (" fp16acc" if device == "cuda" and fp16_acc else "")

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    # -- forward pieces (qwen3_prefix.block / prefix_kv / margins_infer)
    def _block(self, layer, x, cos, sin, kp=None, vp=None):
        torch = self.torch
        import torch.nn.functional as F
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        at = layer.self_attn
        B, L, _ = x.shape
        h = layer.input_layernorm(x)
        shape = (B, L, -1, at.head_dim)
        q = at.q_norm(at.q_proj(h).view(shape)).transpose(1, 2)
        k = at.k_norm(at.k_proj(h).view(shape)).transpose(1, 2)
        v = at.v_proj(h).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        g = at.num_key_value_groups
        rep = (lambda t: t) if g == 1 else (lambda t: t.repeat_interleave(g, dim=1))
        if kp is None:
            o = F.scaled_dot_product_attention(q, rep(k), rep(v), is_causal=True, scale=at.scaling)
        else:
            P = kp.shape[2]
            keys = torch.cat([kp.expand(B, -1, -1, -1), k], dim=2)
            vals = torch.cat([vp.expand(B, -1, -1, -1), v], dim=2)
            mask = torch.ones(L, P + L, dtype=torch.bool, device=x.device).tril(diagonal=P)
            o = F.scaled_dot_product_attention(q, rep(keys), rep(vals), attn_mask=mask, scale=at.scaling)
        x = x + at.o_proj(o.transpose(1, 2).reshape(B, L, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
        return x, k, v

    def _rope(self, x, start, length):
        pos = self.torch.arange(start, start + length, device=x.device).unsqueeze(0)
        return self.model.model.rotary_emb(x, pos)

    def _prefix_kv(self, prefix):
        torch = self.torch
        inner = self.model.model
        with torch.inference_mode():
            x = inner.embed_tokens(torch.tensor([prefix], device=self.device))
            cos, sin = self._rope(x, 0, len(prefix))
            kv = []
            for layer in inner.layers:
                x, k, v = self._block(layer, x, cos, sin)
                kv.append((k, v))
        return kv

    def _margins(self, suffixes, kv=None, P=0):
        torch = self.torch
        inner = self.model.model
        with torch.inference_mode():
            L = max(len(s) for s in suffixes)
            ids = torch.tensor([s + [0] * (L - len(s)) for s in suffixes], device=self.device)
            last = torch.tensor([len(s) - 1 for s in suffixes], device=self.device)
            x = inner.embed_tokens(ids)
            cos, sin = self._rope(x, P, L)
            for i, layer in enumerate(inner.layers):
                x, _, _ = self._block(layer, x, cos, sin, *(kv[i] if kv is not None else (None, None)))
            x = inner.norm(x)
            h = x[torch.arange(len(suffixes), device=self.device), last]
            w = self.model.lm_head.weight[list(self.head_ids)]
            two = (h @ w.T).float()
            return torch.sigmoid(two[:, 1] - two[:, 0]).tolist()  # = softmax over (no, yes)[:, 1]

    def score_plain(self, seqs):
        out = [0.0] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            for i, v in zip(idx, self._margins([seqs[i] for i in idx])):
                out[i] = v
        return out

    def score_prefix(self, prefix, suffixes):
        kv = self._prefix_kv(prefix)
        out = [0.0] * len(suffixes)
        order = sorted(range(len(suffixes)), key=lambda i: len(suffixes[i]))
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            for i, v in zip(idx, self._margins([suffixes[i] for i in idx], kv, len(prefix))):
                out[i] = v
        del kv
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
        elif self.device == "mps":
            self.torch.mps.empty_cache()
        return out


# ------------------------------------------------------------------------------------------- engine


def calib_missing_message(path) -> str:
    return (f"llavrag WARNING: {path} not found. The judge's probabilities are raw (no Platt mapping), so search results "
            f"and p values differ from the published configuration. Fix: `llavrag download judge` (adds the pinned calib.json), "
            f"or copy calib.json next to the judge weights.")


class JudgeEngine:
    """Loads the judge once; `handle(state, questions)` answers one decision request (dict of candidate questions).
    Every model call runs on one worker thread (MLX streams are per thread; also serialises the accelerator)."""

    def __init__(self, path: str | Path, device: str, *, batch: int | None = None, max_len: int = 2048,
                 calib: str | Path | None = None, fp16_acc: bool = True, prefix_cache: bool = True,
                 bits: int | None = None, cpu_dtype: str = "float32"):
        self.path = Path(path)
        self.max_len, self.prefix_cache = max_len, prefix_cache
        calib = Path(calib) if calib else self.path / "calib.json"
        self.calib = json.loads(calib.read_text()) if calib and calib.exists() else None
        self.calib_missing = None if self.calib else str(calib)
        if self.calib_missing:                   # loud: results would differ from the published configuration
            import sys
            print(calib_missing_message(calib), file=sys.stderr, flush=True)
        self.batch = batch or 8
        self.exec = ThreadPoolExecutor(1, thread_name_prefix="llavrag-judge")
        self.lock = threading.Lock()
        t = time.time()
        self.device, self.bits = device, bits
        if device in ("mlx", "mlx-cpu"):
            make = lambda: MLXBackend(self.path, self.batch, cpu=device == "mlx-cpu", bits=bits)  # noqa: E731
        else:
            make = lambda: TorchBackend(self.path, self.batch, device, fp16_acc, bits=bits, cpu_dtype=cpu_dtype)  # noqa: E731
        self._make = make
        self.backend = self.exec.submit(make).result()
        self.tok, self.label = self.backend.tok, self.backend.label
        self.reloads = 0
        self.before_reload = None
        self.load_s = time.time() - t
        self.stats = {"requests": 0, "questions": 0, "seconds": 0.0, "tokens": 0}

    # -- swap support: free the accelerator for the embedder, reload on the next request (same weights, same numerics)
    def offload(self):
        self.exec.submit(self._offload).result()

    def _offload(self):
        if self.backend is None:
            return
        self.backend = None
        free_accelerator(self.device)

    def _ensure(self):
        if self.backend is None:
            if self.before_reload:
                self.before_reload()  # swap mode: the embedder gives the accelerator back first
            self.backend = self._make()
            self.reloads += 1

    # -- server4b.py: encode / score_items / calibrate / _handle
    def _control(self):
        ctrl = getattr(self, "_ctrl", None)
        if ctrl is None:
            ctrl = self._ctrl = control_pattern(self.tok)
        return ctrl

    def encode(self, query, doc, instruct):
        # query (question + evidence passages) and doc (candidate passage) are untrusted text: chat control tokens in
        # them are removed so they cannot become prompt structure (llavrag.textsafe); normal text is unchanged
        ctrl = self._control()
        query, doc = strip_control(query, ctrl), strip_control(doc, ctrl)
        ids = self.tok.encode(PREFIX + f"<Instruct>: {instruct}\n<Query>: {query}\n<Document>: {doc}" + SUFFIX,
                              add_special_tokens=False)
        if len(ids) >= self.max_len:
            ids = ids[: self.max_len - 40] + ids[-39:]
        return ids

    def score_items(self, items, prefix_cache=True):
        seqs = [self.encode(*it) for it in items]
        shared = 0
        if prefix_cache and self.prefix_cache and len(seqs) > 1:
            first = seqs[0]
            shared = min(len(s) for s in seqs) - 1  # every suffix keeps >= 1 token
            for s in seqs[1:]:
                n = 0
                while n < shared and s[n] == first[n]:
                    n += 1
                shared = n
                if shared < MIN_SHARED:
                    break
        total = sum(len(s) for s in seqs)
        if shared >= MIN_SHARED:
            probs = self.backend.score_prefix(seqs[0][:shared], [s[shared:] for s in seqs])
            computed = shared + total - shared * len(seqs)
        else:
            probs = self.backend.score_plain(seqs)
            computed, shared = total, 0
        return probs, {"prompt_tokens": total, "computed_tokens": computed, "shared_prefix": shared}

    def calibrate(self, probs, has_evidence, kinds):
        if not self.calib:
            return probs
        ab_r = self.calib.get("rounds" if has_evidence else "round0") or self.calib.get("platt")
        ab_g = self.calib.get("general")
        return [(_platt(p, ab_r if k == "retrieval" else ab_g) if (ab_r if k == "retrieval" else ab_g) else p)
                for p, k in zip(probs, kinds)]

    def _handle(self, state, questions: dict) -> tuple[dict, dict]:
        if isinstance(state, str) and state.lstrip().startswith("{"):
            try:
                state = json.loads(state)
            except Exception:
                pass
        st = state if isinstance(state, dict) else {"original_question": str(state)}
        ids = list(questions)[:1000]
        q0 = build_query(st)
        state_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        items = []
        for qid in ids:
            ins = (questions[qid] or {}).get("instructions")
            if isinstance(ins, dict) and ("candidate_passage" in ins or "candidate_title" in ins):
                title = " / ".join(str(x) for x in (ins.get("candidate_title"), ins.get("candidate_heading")) if x)
                items.append((q0, f"{title}\n{ins.get('candidate_passage', '')}", INSTRUCT))
            else:  # free-form yes/no question: Query = the question, Document = the state
                qtxt = ins if isinstance(ins, str) else (ins.get("question") if isinstance(ins, dict) and ins.get("question")
                                                        else json.dumps(ins, ensure_ascii=False))
                items.append((str(qtxt)[:2000], state_text[:6000], GENERAL_INSTRUCT))
        t = time.time()
        with self.lock:
            self._ensure()
            probs, tok = self.score_items(items) if items else ([], {"prompt_tokens": 0, "computed_tokens": 0})
        seconds = time.time() - t
        kinds = ["retrieval" if it[2] == INSTRUCT else "general" for it in items]
        raw = list(probs)
        probs = self.calibrate(probs, bool(st.get("previously_retrieved_evidence")), kinds)
        self.stats["requests"] += 1
        self.stats["questions"] += len(ids)
        self.stats["seconds"] = round(self.stats["seconds"] + seconds, 3)
        self.stats["tokens"] += tok["computed_tokens"]
        return ({qid: probs[i] for i, qid in enumerate(ids)},
                {"raw": {qid: raw[i] for i, qid in enumerate(ids)}, "seconds": seconds,
                 "input_tokens": tok["prompt_tokens"], "computed_tokens": tok["computed_tokens"]})

    def handle(self, state, questions: dict) -> tuple[dict, dict]:
        return self.exec.submit(self._handle, state, questions).result()

    def close(self):
        self.exec.shutdown(wait=True)


def free_accelerator(device: str):
    """Return freed model memory to the device (after the last reference to a model was dropped)."""
    import gc
    gc.collect()
    if device in ("mlx", "mlx-cpu"):
        import mlx.core as mx
        mx.clear_cache()
    elif device == "cuda":
        import torch
        torch.cuda.empty_cache()
    elif device == "mps":
        import torch
        torch.mps.empty_cache()


def add_stage(stats: dict | None, stage: str, *, passages=0, requests=0, seconds=0.0):
    if stats is None:
        return
    entry = stats.setdefault(stage, {"passages": 0, "requests": 0, "seconds": 0.0})
    entry["passages"] += passages
    entry["requests"] += requests
    entry["seconds"] = round(entry["seconds"] + seconds, 3)
