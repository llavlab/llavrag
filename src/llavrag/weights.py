"""Model weights: resolved from a local path, or downloaded once (resumable, sha256-checked) from the base URL in the
built-in manifest (manifests/*.json). Overrides: LLAVRAG_JUDGE_PATH / LLAVRAG_EMBED_PATH (use a local directory as it
is, no copy), LLAVRAG_JUDGE_URL / LLAVRAG_EMBED_URL (another base URL; http(s):// or file://) and
`llavrag download judge|embedder --from DIR_OR_URL` (copy from a local directory or URL into ~/.llavrag/models, with
the same sha256 checks).

The judge downloads from its Hugging Face repository (llav 4B, huggingface.co/llavapp/llav-4b). If the base URL answers
401/403/404 (for example before the weights are published), the download stops with a message that names the URL and
the local-copy options. To swap in a new judge: write a manifest with its files + sha256 (scripts/make_manifest.py)
and point LLAVRAG_JUDGE_MANIFEST at it."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config

HERE = Path(__file__).resolve().parent
KINDS = {"judge": "JUDGE", "embedder": "EMBED"}
PLACEHOLDER = "REPLACE-ME"


def manifest(kind: str) -> dict:
    env = os.environ.get(f"LLAVRAG_{KINDS[kind]}_MANIFEST")
    path = Path(env).expanduser() if env else HERE / "manifests" / f"{kind}.json"
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class Progress:
    """Bytes to fetch across one run (several files, both models), for the overall ETA on the progress line."""

    def __init__(self, total: int = 0):
        self.total, self.done, self.t0 = int(total), 0, time.time()

    def eta(self) -> float | None:
        dt = time.time() - self.t0
        if self.done <= 0 or dt <= 0 or self.total <= self.done:
            return None
        return (self.total - self.done) / (self.done / dt)


def _hms(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    seconds = int(seconds + 0.5)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else (
        f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s")


def _fetch(url: str, dest: Path, size: int | None, quiet: bool, progress: Progress | None = None):
    part = dest.with_name(dest.name + ".part")
    if url.startswith("file://"):
        src = Path(urllib.request.url2pathname(url[7:]))
        with src.open("rb") as fin, config.open_private(part, "wb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 24)
        part.rename(dest)
        return
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "llavrag-local"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        mode = "ab" if have and r.status == 206 else "wb"
        if mode == "wb":
            have = 0
        total = size or (have + int(r.headers.get("Content-Length") or 0))
        start, t, last = have, time.time(), 0.0
        with config.open_private(part, mode) as f:
            while block := r.read(1 << 22):
                f.write(block)
                have += len(block)
                if progress is not None:
                    progress.done += len(block)
                if not quiet and time.time() - last > 2:
                    last = time.time()
                    rate = (have - start) / max(last - t, 1e-6)
                    eta = (total - have) / rate if total and rate > 0 else None
                    line = (f"\r  {dest.name}: {have / 1e9:.2f}/{(total or 0) / 1e9:.2f} GB ({rate / 1e6:.0f} MB/s, "
                            f"ETA {_hms(eta)}")
                    if progress is not None and progress.total > total:
                        line += f"; all models {_hms(progress.eta())}"
                    print(line + ")   ", end="", file=sys.stderr, flush=True)
    if not quiet:
        print(file=sys.stderr)
    part.rename(dest)


def _local_copy_hint(kind: str, name: str) -> str:
    return (f"Use a local copy: LLAVRAG_{KINDS[kind]}_PATH=/path/to/{name} (used in place), or "
            f"`llavrag download {kind} --from /path/to/{name}` (copied and sha256-checked), "
            f"or set LLAVRAG_{KINDS[kind]}_URL=<base url>.")


def _not_available(kind: str, m: dict, url: str, err: Exception) -> SystemExit:
    """Clear message for a download URL that does not answer with the file (not published yet, moved, or offline)."""
    page = m.get("page")
    if isinstance(err, urllib.error.HTTPError) and err.code in (401, 403, 404):
        why = (f"HTTP {err.code} ({'not found' if err.code == 404 else 'not authorised'}). "
               "The weights may not be published yet" + (f": see {page}" if page else "") + ".")
        if err.code == 401:
            why += " Hugging Face also answers 401 for a repository that does not exist yet."
    elif isinstance(err, urllib.error.HTTPError):
        why = f"HTTP {err.code} {err.reason}; try again later."
    elif isinstance(err, FileNotFoundError):
        why = "The file is missing from that directory."
    else:
        why = f"{getattr(err, 'reason', err)}; check the network connection and try again."
    return SystemExit(f"llavrag download: the {kind} weights ({m['name']}) are not available from\n  {url}\n{why}\n"
                      + _local_copy_hint(kind, m["name"]))


def missing_bytes(kind: str) -> int:
    """Bytes still to download for `kind` (0 when present or used in place); a resumed .part counts as fetched."""
    if os.environ.get(f"LLAVRAG_{KINDS[kind]}_PATH"):
        return 0
    m = manifest(kind)
    target = config.models_dir() / m["name"]
    if (target / ".complete").exists():
        return 0
    left = 0
    for f in m["files"]:
        dest, part, size = target / f["path"], target / (f["path"] + ".part"), f.get("size", 0)
        if dest.exists() and dest.stat().st_size == size:
            continue
        left += max(size - (part.stat().st_size if part.exists() else 0), 0)
    return left


def ensure(kind: str, quiet: bool = False, source: str | None = None, progress: Progress | None = None) -> Path:
    """Directory holding the weights for `kind` ('judge' or 'embedder'); downloads missing files first.
    source: a local directory or base URL to fetch from instead of the manifest URL (sha256 still checked).
    progress: shared byte counter for an overall ETA across several calls (both models)."""
    local = os.environ.get(f"LLAVRAG_{KINDS[kind]}_PATH")
    if local and not source:
        path = Path(local).expanduser()
        if not (path / "config.json").exists():
            raise SystemExit(f"LLAVRAG_{KINDS[kind]}_PATH={path} has no config.json")
        return path
    m = manifest(kind)
    target = config.models_dir() / m["name"]
    marker = target / ".complete"
    if marker.exists() and not source:
        return target
    if source and "://" not in source:
        src = Path(source).expanduser().resolve()
        if not src.is_dir():
            raise SystemExit(f"--from {source}: not a directory")
        source = src.as_uri()
    base = source or os.environ.get(f"LLAVRAG_{KINDS[kind]}_URL") or m["url"]
    if PLACEHOLDER in base:
        raise SystemExit(f"The {kind} weights are not published yet (manifest URL is a placeholder).\n"
                         + _local_copy_hint(kind, m["name"]))
    config.private_dir(target)
    if not quiet:
        total = sum(f.get("size", 0) for f in m["files"]) / 1e9
        print(f"downloading {m['name']} ({total:.1f} GB) from {base} -> {target}", file=sys.stderr, flush=True)
    for f in m["files"]:
        dest = target / f["path"]
        config.private_dir(dest.parent)
        if dest.exists() and dest.stat().st_size == f.get("size", dest.stat().st_size) and _sha256(dest) == f["sha256"]:
            continue
        url = base.rstrip("/") + "/" + f["path"]
        try:
            _fetch(url, dest, f.get("size"), quiet, progress)
        except (urllib.error.URLError, TimeoutError, FileNotFoundError) as e:  # HTTPError is a URLError
            if not quiet:
                print(file=sys.stderr)
            raise _not_available(kind, m, url, e) from None
        got = _sha256(dest)
        if got != f["sha256"]:
            dest.unlink()
            raise SystemExit(f"sha256 mismatch for {f['path']}: got {got}, want {f['sha256']}")
    config.write_private(marker, json.dumps({"name": m["name"], "url": base, "time": time.strftime("%F %T")}))
    return target


def verify(path: Path, kind: str) -> list[str]:
    """Files whose sha256 differs from the manifest (empty list = all good)."""
    bad = []
    for f in manifest(kind)["files"]:
        p = path / f["path"]
        if not p.exists() or _sha256(p) != f["sha256"]:
            bad.append(f["path"])
    return bad
