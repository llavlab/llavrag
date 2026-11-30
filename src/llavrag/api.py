"""Python API helpers (the CLI uses the same code)."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def build_index(paths, index: str | os.PathLike | None = None, *, device: str | None = None, passage_chars: int = 1200,
                embed_batch: int = 16, cjk: str = "bigram", code: bool = False, embed_device: str | None = None,
                embed_bits: int | None = None, cpu_dtype: str | None = None, quiet: bool = False,
                follow_symlinks: bool = False, max_file_mb: float | None = None) -> dict:
    """Index files/folders into an index (a name under ~/.llavrag/indexes or a directory). Returns the index manifest.
    Re-running on the same folder only embeds passages that are new or changed. Symbolic links that leave a folder are
    skipped unless follow_symlinks; files over max_file_mb (default $LLAVRAG_MAX_FILE_MB or 256) are skipped."""
    from . import backend, config, weights
    from .embed import Embedder
    from .index import build
    from .placement import plan_index
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    if cjk == "jieba":
        try:
            import jieba  # noqa: F401
        except ImportError:
            raise SystemExit("--cjk jieba needs jieba: pip install 'llavrag[cjk]'") from None
    index_dir = config.resolve_index(str(index) if index is not None else None)
    dev = backend.resolve(device or config.device())
    embed_path = weights.ensure("embedder", quiet)
    edev_req = None if embed_device in (None, "auto", "swap") else backend.resolve(embed_device)
    plan = plan_index(dev, embed_path, embed_device=edev_req, embed_bits=embed_bits, cpu_dtype=cpu_dtype)
    edev, ebits = plan.embed_device, (plan.embed_bits if plan.embed_bits < 16 else None)
    if not quiet:
        print(f"placement: embedder only, {edev} {'8-bit' if ebits else 'fp16'}" + "".join(f"; {n}" for n in plan.notes),
              file=sys.stderr)
    base = weights.manifest("embedder")["name"] if not os.environ.get("LLAVRAG_EMBED_PATH") else Path(embed_path).name
    name = f"{base}@{edev}" + (f"-{ebits}bit" if ebits else "")
    return build([Path(p) for p in paths], index_dir,
                 lambda: Embedder(embed_path, edev, bits=ebits, cpu_dtype=plan.cpu_dtype),
                 passage_chars=passage_chars, embed_batch=embed_batch, embedder_name=name, cjk=cjk, code=code,
                 follow_symlinks=follow_symlinks, max_file_mb=max_file_mb)
