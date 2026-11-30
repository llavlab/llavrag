"""Backend auto-detection: Apple Silicon -> MLX (GPU), NVIDIA -> PyTorch CUDA, otherwise PyTorch CPU (tiny tests).
`mps` (PyTorch on the Apple GPU) is available on request; it is what the reference dense server used."""
from __future__ import annotations

import importlib.util
import platform
import sys


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def resolve(requested: str = "auto") -> str:
    requested = (requested or "auto").lower()
    if requested not in ("auto", "mlx", "cuda", "mps", "cpu", "mlx-cpu"):
        raise SystemExit(f"unknown device {requested!r} (auto, mlx, cuda, mps, cpu)")
    if requested != "auto":
        return requested
    if sys.platform == "darwin" and platform.machine() == "arm64" and _has("mlx") and _has("mlx_lm"):
        return "mlx"
    if _has("torch"):
        import torch
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if _has("mlx"):
        return "mlx-cpu"
    raise SystemExit("no backend: install mlx + mlx-lm (Apple Silicon) or torch (NVIDIA / CPU)")


def describe(device: str) -> str:
    if device in ("mlx", "mlx-cpu"):
        import mlx.core as mx
        return f"mlx {mx.__version__} ({'gpu' if device == 'mlx' else 'cpu'})"
    import torch
    if device == "cuda":
        return f"torch {torch.__version__} cuda {torch.cuda.get_device_name(0)}"
    return f"torch {torch.__version__} {device}"


_CUDA_READY = False


def cuda_setup():
    """Per-process CUDA settings, applied once before the first model goes to the GPU:
    LLAVRAG_CUDA_MEMORY_FRACTION (e.g. 0.95) caps PyTorch's allocator on GPU 0, so a model that does not fit raises an
    out-of-memory error instead of spilling into shared system memory (WSL2 / Windows drivers do that silently)."""
    global _CUDA_READY
    if _CUDA_READY:
        return
    import os
    import torch
    frac = os.environ.get("LLAVRAG_CUDA_MEMORY_FRACTION")
    if frac:
        torch.cuda.set_per_process_memory_fraction(float(frac), 0)
    _CUDA_READY = True


def has_accelerate() -> bool:
    return _has("accelerate")
