#!/usr/bin/env python3
"""Write a llavrag weights manifest for a directory: files (+ size, sha256) and the base URL they will be served from.
  python scripts/make_manifest.py DIR --name NAME --url BASE_URL [--kind judge|embedder] [--include GLOB ...] > m.json"""
import argparse, fnmatch, hashlib, json
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("dir", type=Path); ap.add_argument("--name", required=True); ap.add_argument("--url", required=True)
ap.add_argument("--kind", default="judge"); ap.add_argument("--include", nargs="*", default=None)
ap.add_argument("--note", default="")
a = ap.parse_args()
files = []
for p in sorted(a.dir.rglob("*")):
    rel = str(p.relative_to(a.dir))
    if not p.is_file() or rel.startswith(".") or rel == "MANIFEST.json":
        continue
    if a.include and not any(fnmatch.fnmatch(rel, g) for g in a.include):
        continue
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    files.append({"path": rel, "size": p.stat().st_size, "sha256": h.hexdigest()})
print(json.dumps({"name": a.name, "kind": a.kind, "url": a.url, "note": a.note, "files": files}, indent=1))
