"""Paths and settings. Everything can be overridden with environment variables:

  LLAVRAG_HOME          base directory for weights and caches (default ~/.llavrag)
  LLAVRAG_DEVICE        auto | mlx | cuda | mps | cpu   (default auto)
  LLAVRAG_JUDGE_PATH    local judge weights directory (skips download)
  LLAVRAG_JUDGE_URL     base URL the judge files are downloaded from (overrides the built-in manifest URL)
  LLAVRAG_EMBED_PATH    local Qwen3-Embedding-4B directory (skips download)
  LLAVRAG_EMBED_URL     base URL for the embedder files
  LLAVRAG_INDEX         default index for `index` / `search` / `mcp` (a name under ~/.llavrag/indexes or a path;
                        default: "default")
  LLAVRAG_MAX_FILE_MB   size cap per input file when indexing (default 256)

Folders that llavrag creates (the home directory, indexes, model folders) get mode 0700 and the files it writes there
mode 0600.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_INDEX = "default"


def home() -> Path:
    """The base directory (not created here; private_dir() creates it 0700 when something is first written)."""
    return Path(os.environ.get("LLAVRAG_HOME", Path.home() / ".llavrag")).expanduser()


def private_dir(path: Path) -> Path:
    """Create `path` and any missing parent folders with mode 0700 (only the user can list or read them). Folders that
    already exist keep their mode."""
    path = Path(path)
    missing = []
    p = path
    while not p.is_dir():
        missing.append(p)
        if p.parent == p:
            break
        p = p.parent
    for d in reversed(missing):
        try:
            d.mkdir(mode=0o700)
        except FileExistsError:
            pass
    return path


def open_private(path: Path, mode: str = "wb", encoding: str | None = None):
    """Open a file for writing with mode 0600 (also tightened if the file existed). mode: "wb", "ab", "w" or "a".
    A symbolic link at `path` is refused (O_NOFOLLOW), so a planted link cannot redirect the write."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode.startswith("a") else os.O_TRUNC) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
    except OSError:
        pass
    return os.fdopen(fd, mode, encoding=encoding) if "b" not in mode else os.fdopen(fd, mode)


def write_private(path: Path, data: str | bytes) -> None:
    """Write a whole file with mode 0600."""
    if isinstance(data, str):
        with open_private(path, "w", encoding="utf-8") as f:
            f.write(data)
    else:
        with open_private(path, "wb") as f:
            f.write(data)


def models_dir() -> Path:
    return home() / "models"


def cache_dir() -> Path:
    return home() / "cache"


def resolve_index(arg: str | None = None) -> Path:
    """A bare name (no path separator, not starting with . or ~) is an index under ~/.llavrag/indexes/; anything else
    is a directory path."""
    value = arg or os.environ.get("LLAVRAG_INDEX") or DEFAULT_INDEX
    if os.sep in value or value.startswith((".", "~")) or (os.altsep and os.altsep in value):
        return Path(value).expanduser().resolve()
    return home() / "indexes" / value


def device() -> str:
    return os.environ.get("LLAVRAG_DEVICE", "auto").lower()
