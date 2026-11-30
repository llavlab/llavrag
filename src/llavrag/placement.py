"""Where the two models run, decided from free memory (overridable).

Rules
  * `llavrag index` loads only the embedder; `search` / `mcp` load the judge and the embedder.
  * The judge goes on the accelerator (CUDA GPU / Apple GPU via MLX) in fp16 when it fits: that is the exact-parity
    path. The embedder joins it only if both fit; otherwise the embedder runs on the CPU (it only embeds four short
    queries per question at search time), so a single 12 GB NVIDIA card holds just the judge.
  * When RAM is short (NVIDIA) or on Apple Silicon (one memory pool, so "CPU" saves nothing), the embedder is swapped
    instead: it takes the accelerator only for each query batch while the judge is unloaded (exact fp16 numerics, two
    model loads per question). Only if even one fp16 model does not fit, 8-bit is used, with a notice: 8-bit is close to
    but not bit-identical with the fp16 results.
  * Every choice can be forced: --judge-device, --embed-device, --judge-bits, --embed-bits (16 or 8),
    --cpu-dtype (float32 or bfloat16 for models placed on the CPU).

Memory model (measured on MLX 2026-11-26, one MuSiQue search each): fp16 weights 8.04 GB per model, 8-bit (affine,
group 64; embeddings kept fp16) 4.64 GB; search peaks: judge fp16 + embedder fp16 18.5 GB, fp16 + 8-bit 15.1 GB,
8-bit + 8-bit at batch 4 11.0 GB. Budget: judge working memory 0.32 GB (fp16) / 0.42 GB (8-bit) per sequence in a
batch, embedder 0.4 GB at search time and 1.0 GB when indexing; CPU fp32 copies take twice the fp16 size. When the
judge has to drop to 8-bit, its batch also drops to 4 if needed (16 GB Macs)."""
from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

GB = 1e9
FP16_GB = 8.04
EMBED_ROWS_GB = 0.78  # embedding table, never quantized
ACT_JUDGE_PER_SEQ_GB = {16: 0.32, 8: 0.42}  # judge working memory per sequence in a forward batch (MLX, measured)
ACT_JUDGE_PER_SEQ_CUDA_GB = {16: 0.2, 8: 0.25}  # CUDA path shares the prefix K/V by views (estimate; see cuda_smoke)
ACT_EMBED_SEARCH_GB = 0.4  # four short queries per question
ACT_EMBED_INDEX_GB = 1.0  # batches of 16 passages
RESERVE_GB = {"cuda": 0.7, "apple": 0.5, "cpu": 2.0}


def weights_gb(path: str | Path | None) -> float:
    try:
        return sum(p.stat().st_size for p in Path(path).glob("*.safetensors")) / GB or FP16_GB
    except Exception:  # noqa: BLE001
        return FP16_GB


def size_gb(fp16_gb: float, bits: int) -> float:
    if bits >= 16:
        return fp16_gb
    return EMBED_ROWS_GB + (fp16_gb - EMBED_ROWS_GB) * (bits + 0.5) / 16


@dataclass
class Memory:
    kind: str                 # "cuda" | "apple" | "cpu"
    accel_free_gb: float      # free accelerator memory (Apple: usable unified memory)
    accel_total_gb: float
    ram_free_gb: float
    note: str = ""


def _ram_free_gb() -> float:
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
            page = int(re.search(r"page size of (\d+)", out).group(1))
            pages = sum(int(re.search(rf"{k}:\s+(\d+)", out).group(1))
                        for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
            return pages * page / GB
        except Exception:  # noqa: BLE001
            return 0.0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GB
    except OSError:
        pass
    return 0.0


def probe(device: str) -> Memory:
    ram = _ram_free_gb()
    if device == "cuda":
        import torch
        free, total = torch.cuda.mem_get_info(0)
        frac = os.environ.get("LLAVRAG_CUDA_MEMORY_FRACTION")
        if frac:  # the allocator cap (backend.cuda_setup) is the real limit
            free = min(free, float(frac) * total)
        return Memory("cuda", free / GB, total / GB, ram, torch.cuda.get_device_name(0))
    if device == "mlx":
        try:
            import mlx.core as mx
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            limit = info.get("max_recommended_working_set_size", 0) / GB
            total = info.get("memory_size", 0) / GB
        except Exception:  # noqa: BLE001
            limit = total = 0.0
        usable = min(ram, limit) if limit else ram
        return Memory("apple", usable, total, ram, f"metal working set {limit:.1f} GB, free RAM {ram:.1f} GB")
    return Memory("cpu", ram, ram, ram)


@dataclass
class Plan:
    judge_device: str
    judge_bits: int
    embed_device: str
    embed_bits: int
    cpu_dtype: str = "float32"
    exact: bool = True
    notes: list = field(default_factory=list)
    judge_batch: int = 8

    def describe(self) -> str:
        if self.judge_device == "-":
            j = "judge remote"
        else:
            j = (f"judge {self.judge_device} {'fp16' if self.judge_bits == 16 else f'{self.judge_bits}-bit'}"
                 f" (batch {self.judge_batch})")
        e = (f"embedder swap (loaded on demand) {'8-bit' if self.embed_bits == 8 else 'fp16'}" if self.embed_device == "swap"
             else f"embedder {self.embed_device} " + ("8-bit" if self.embed_bits == 8 else
                                                     (self.cpu_dtype if self.embed_device in ("cpu", "mlx-cpu") else "fp16")))
        return f"{j}; {e}" + ("" if self.exact else " (not the exact-parity configuration)")

    def as_dict(self):
        return asdict(self)


def _cpu_device(accel: str) -> str:
    import importlib.util
    if importlib.util.find_spec("torch") is not None:
        return "cpu"
    return "mlx-cpu" if accel == "mlx" else "cpu"


def plan_search(accel: str, judge_path=None, embed_path=None, *, judge_device=None, embed_device=None,
                judge_bits=None, embed_bits=None, cpu_dtype=None, judge_batch=None, mem: Memory | None = None) -> Plan:
    """Placement for search (judge + embedder). `accel` = resolved backend (mlx, cuda, mps, cpu, mlx-cpu).
    judge_device "-" = the judge is not local (http / plugin backend)."""
    jw, ew = weights_gb(judge_path), weights_gb(embed_path)
    if accel in ("cpu", "mlx-cpu", "mps"):
        mem = mem or probe("cpu")
        jb, eb = judge_bits or 16, embed_bits or 16
        dtype = cpu_dtype or ("float32" if accel == "mps" or mem.ram_free_gb >= 2 * (jw + ew) + RESERVE_GB["cpu"]
                              else "bfloat16")
        return Plan(judge_device or accel, jb, embed_device or accel, eb, dtype, exact=False,
                    notes=[f"{accel} backend; free RAM {mem.ram_free_gb:.1f} GB"])
    mem = mem or probe(accel)
    free = mem.accel_free_gb - RESERVE_GB.get(mem.kind, 1.0)
    remote = judge_device == "-"
    cpu = _cpu_device(accel)
    bnb = True
    if mem.kind == "cuda":
        import importlib.util
        bnb = importlib.util.find_spec("bitsandbytes") is not None and importlib.util.find_spec("accelerate") is not None

    def need_j(bits, batch):
        act = ACT_JUDGE_PER_SEQ_CUDA_GB if mem.kind == "cuda" else ACT_JUDGE_PER_SEQ_GB
        return 0.0 if remote else size_gb(jw, bits) + act[16 if bits >= 16 else 8] * batch

    def need_e(bits):
        return size_gb(ew, bits) + ACT_EMBED_SEARCH_GB

    # candidate configurations, best first: (judge bits, judge batch, embedder device, embedder bits)
    ram_fp32 = mem.ram_free_gb >= 2 * ew + ACT_EMBED_SEARCH_GB + RESERVE_GB["cpu"]
    if mem.kind == "cuda":
        # CPU fp32 query embedding when RAM is ample; otherwise "swap" (the embedder takes the GPU only for each query
        # batch while the judge is unloaded: exact fp16 numerics, no extra RAM, two model loads per question)
        combos = [(16, 8, accel, 16)] + ([(16, 8, cpu, 16)] if ram_fp32 else []) + [(16, 8, "swap", 16)] \
            + ([(16, 8, cpu, 16)] if not ram_fp32 else []) \
            + ([(8, 8, cpu, 16)] if (bnb and ram_fp32) else []) \
            + ([(8, 8, "swap", 16), (8, 4, "swap", 16), (8, 8, "swap", 8), (8, 4, "swap", 8)] if bnb else []) \
            + ([(8, 8, cpu, 16), (8, 4, cpu, 16)] if (bnb and not ram_fp32) else [])
    else:  # apple: one memory pool; swap keeps fp16 when both do not fit, then 8-bit; CPU only when forced
        combos = [(16, 8, accel, 16), (16, 8, "swap", 16), (16, 8, accel, 8), (8, 8, accel, 8), (8, 4, accel, 8),
                  (16, 8, cpu, 16), (8, 4, cpu, 16)]
    if remote:
        combos = [(16, 8, accel, 16), (16, 8, cpu if mem.kind == "cuda" else accel, 16 if mem.kind == "cuda" else 8)]
    if embed_device and all(c[2] != embed_device for c in combos):  # an explicitly requested device (e.g. mps on a Mac)
        combos = [(16, 8, embed_device, 16), (8, 8, embed_device, 16), (8, 4, embed_device, 16)] + combos
    forced = lambda c: ((judge_bits is None or c[0] == judge_bits) and (judge_batch is None or c[1] == judge_batch)  # noqa: E731
                        and (embed_device is None or c[2] == embed_device) and (embed_bits is None or c[3] == embed_bits))
    jdev = judge_device if judge_device not in (None, "-") else (accel if not remote else "-")

    def fits(c):
        jb, jbatch, edev, eb = c
        j = need_j(jb, jbatch) if jdev == accel else 0
        if edev == "swap":  # never resident together
            return max(j, need_e(eb)) <= free
        if edev in ("cpu", "mlx-cpu") and mem.kind == "cuda":  # the CPU copy needs RAM (bf16 at least)
            return j <= free and mem.ram_free_gb >= size_gb(ew, 16) + ACT_EMBED_SEARCH_GB + RESERVE_GB["cpu"]
        e = need_e(eb) if edev == accel else (2 * need_e(16) if mem.kind == "apple" else 0)  # apple: shared pool
        return j + e <= free

    if embed_device is None and mem.kind == "apple":
        combos = [c for c in combos if c[2] in (accel, "swap")]
    if remote:  # nothing to swap with
        combos = [c for c in combos if c[2] != "swap"]
    choice = next((c for c in combos if forced(c) and fits(c)), None)
    notes = []
    if choice is None and mem.kind == "cuda" and not bnb and judge_bits is None and not remote:
        raise SystemExit(f"the fp16 judge needs ~{need_j(16, 8) + RESERVE_GB['cuda']:.1f} GB of GPU memory, {mem.accel_free_gb:.1f} GB "
                         "is free. Install bitsandbytes for the 8-bit judge (pip install 'llavrag[cuda8bit]'), free GPU "
                         "memory, or run the judge on the CPU (--judge-device cpu, slow).")
    if choice is None:
        # nothing fits as requested: honour explicit flags, else take the smallest configuration and warn
        jb = judge_bits or (8 if (mem.kind != "cuda" or bnb) else 16)
        choice = (jb, judge_batch or (4 if jb == 8 else 8), embed_device or (cpu if mem.kind == "cuda" else accel),
                  embed_bits or (8 if mem.kind != "cuda" else 16))
        notes.append(f"WARNING: only {mem.accel_free_gb:.1f} GB usable ({mem.note or mem.kind}); this configuration "
                     f"needs ~{(need_j(choice[0], choice[1]) if jdev == accel else 0) + (need_e(choice[3]) if choice[2] == accel else 0) + RESERVE_GB.get(mem.kind, 1):.1f} GB "
                     "and may swap or fail. Close other apps or use smaller settings.")
    jb, jbatch, edev, eb = choice
    if not remote and jb == 8:
        notes.append(f"{mem.accel_free_gb:.1f} GB usable: judge in 8-bit (fp16 needs ~{need_j(16, 8) + RESERVE_GB.get(mem.kind, 1):.1f} GB)")
    if eb == 8:
        notes.append("embedder in 8-bit")
    dtype = cpu_dtype or "float32"
    if edev == "swap":
        notes.append("judge and embedder do not fit together: the embedder takes the accelerator only for each query "
                     "batch while the judge is unloaded (same fp16 numerics; two model loads per question)")
    if edev in ("cpu", "mlx-cpu"):
        notes.append("embedder on the CPU (the GPU keeps the judge only); query vectors can differ from the GPU path at "
                     "the margins (tests/parity/README.md)")
        if cpu_dtype is None and mem.ram_free_gb < 2 * ew + ACT_EMBED_SEARCH_GB + RESERVE_GB["cpu"]:
            dtype = "bfloat16"
            notes.append(f"free RAM {mem.ram_free_gb:.1f} GB: CPU embedder in bfloat16")
    exact = (remote or (jdev == accel and jb == 16 and jbatch == 8)) and eb == 16 and edev in (accel, "swap")
    plan = Plan(jdev, jb, edev, eb, dtype, exact, notes)
    plan.judge_batch = jbatch
    return plan


def plan_index(accel: str, embed_path=None, *, embed_device=None, embed_bits=None, cpu_dtype=None,
               mem: Memory | None = None) -> Plan:
    """Placement for indexing: only the embedder is loaded."""
    ew = weights_gb(embed_path)
    if accel in ("cpu", "mlx-cpu", "mps") or embed_device:
        dev = embed_device or accel
        return Plan("-", 0, dev, embed_bits or 16, cpu_dtype or "float32", exact=True)
    mem = mem or probe(accel)
    free = mem.accel_free_gb - RESERVE_GB.get(mem.kind, 1.0)
    eb = embed_bits or (16 if free >= size_gb(ew, 16) + ACT_EMBED_INDEX_GB else 8)
    notes = [] if eb == 16 else [f"only {mem.accel_free_gb:.1f} GB free: embedder in 8-bit"]
    return Plan("-", 0, accel, eb, cpu_dtype or "float32", exact=eb == 16, notes=notes)
