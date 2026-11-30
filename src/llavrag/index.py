"""On-disk index: one directory with

  llavrag-index.json   manifest (format, sources with sha256, passage/chunk counts, embedder, settings)
  corpus.json          corpus rows {title, text, source, page, heading} (one row = one passage = one document of the
                       retrieval core)
  lex.sqlite           the core's lexical index (llavrag.core.lexical: SQLite FTS5 over normalised tokens, FTS5's
                       built-in bm25(); rows longer than 2,048 characters are split into chunks at sentence ends)
  dense.npy            Qwen3-Embedding-4B vectors, float16, row i = corpus row i
  dense-keys.json      sha256 of each embedded "title\\ntext" (re-indexing only embeds new or changed passages)

Indexes built by llavrag 0.2 (bm25.sqlite) are not readable by 0.3: run `llavrag index` again (dense vectors of
unchanged passages are reused).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__, ingest
from .config import open_private, private_dir, write_private
from .core import lexical

MANIFEST = "llavrag-index.json"
FORMAT = 3          # 0.3.0: the retrieval core's lex.sqlite (0.2.x: bm25.sqlite, format 2)
MAX_CHUNK_CHARS = 2048  # the core's chunk size (frozen v0.3 configuration)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


def collect(sources: list[Path], index_dir: Path | None = None, *, passage_chars: int = ingest.DEFAULT_PASSAGE_CHARS,
            code: bool = False, follow_symlinks: bool = False,
            max_file_mb: float | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """Parse every supported file under `sources` -> (rows, files, skipped). Symbolic links that leave a source folder
    are skipped (listed in `skipped`) unless follow_symlinks; files over the size cap are skipped with the reason."""
    rows, files, skipped = [], [], []
    max_bytes = ingest.max_file_bytes(max_file_mb)
    for root in sources:
        root = root.resolve()
        links: list[dict] = []
        found = ingest.discover(root, code=code, follow_symlinks=follow_symlinks, skipped=links)
        for s in links:
            log(f"  skip {s['path']}: {s['error']}")
        skipped.extend(links)
        if not found:
            kinds = sorted(ingest.SUFFIXES) + (sorted(ingest.CODE_SUFFIXES) if code else [])
            log(f"no supported files under {root} (supported: {', '.join(sorted(set(kinds)))})")
        for path in found:
            if index_dir is not None and index_dir.resolve() in path.resolve().parents:
                continue
            rel = path.name if root.is_file() else str(path.relative_to(root))
            source = str(path)
            try:
                doc = ingest.load_document(path, code=code, rel=rel, max_bytes=max_bytes)
                doc_rows = ingest.passages(doc, source, passage_chars)
            except Exception as error:  # unreadable file: report and keep going
                skipped.append({"path": source, "error": repr(error)[:300]})
                log(f"  skip {rel}: {error!r:.200}")
                continue
            if not doc_rows:
                skipped.append({"path": source, "error": "no text extracted"})
                log(f"  skip {rel}: no text extracted (scanned PDF? OCR it first)")
                continue
            files.append({"path": source, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "kind": doc["kind"], "passages": len(doc_rows), "first_row": len(rows)})
            rows.extend(doc_rows)
    return rows, files, skipped


def build(sources: list[Path], index_dir: Path, embedder_factory, *, passage_chars: int = ingest.DEFAULT_PASSAGE_CHARS,
          embed_batch: int = 16, embedder_name: str = "", cjk: str = "bigram", code: bool = False,
          follow_symlinks: bool = False, max_file_mb: float | None = None) -> dict:
    """Parse every supported file under `sources`, then build the lexical and dense indexes (build_rows)."""
    t0 = time.time()
    rows, files, skipped = collect(sources, index_dir, passage_chars=passage_chars, code=code,
                                   follow_symlinks=follow_symlinks, max_file_mb=max_file_mb)
    if not rows:
        raise SystemExit("nothing to index")
    log(f"parsed {len(files)} files -> {len(rows)} passages ({time.time() - t0:.1f}s)")
    return build_rows(rows, index_dir, embedder_factory, embed_batch=embed_batch, embedder_name=embedder_name, cjk=cjk,
                      extra={"sources": [str(s.resolve()) for s in sources], "files": files, "skipped": skipped,
                             "passage_chars": passage_chars, "code": code}, t0=t0)


def build_rows(rows: list[dict], index_dir: Path, embedder_factory=None, *, vectors: np.ndarray | None = None,
               embed_batch: int = 16, embedder_name: str = "", cjk: str = "bigram", extra: dict | None = None,
               t0: float | None = None) -> dict:
    """Write corpus.json, build lex.sqlite with the retrieval core and the dense vectors for `rows` (each a dict with
    title and text). `vectors` (row-aligned, e.g. from another build of the same corpus) skips embedding."""
    t0 = t0 or time.time()
    private_dir(index_dir)                       # new folders 0700, files 0600: the index holds document text
    corpus_path = index_dir / "corpus.json"
    write_private(corpus_path, json.dumps(rows, ensure_ascii=False))

    t1 = time.time()
    lexical.build(rows, index_dir / "lex.sqlite", corpus_sha=lexical.corpus_sha256(corpus_path), max_chars=MAX_CHUNK_CHARS,
                  cjk=cjk)
    (index_dir / "lex.sqlite").chmod(0o600)
    lex = lexical.LexIndex(index_dir / "lex.sqlite")
    chunks = lex.meta["chunks"]
    log(f"lexical index: {chunks} chunks, {len(lex.df)} terms ({time.time() - t1:.1f}s)")
    del lex
    stale = index_dir / "bm25.sqlite"  # 0.2 index file
    if stale.exists():
        stale.unlink()

    from .embed import doc_text
    keys = [_sha(doc_text(r)) for r in rows]
    t2 = time.time()
    embedded = 0
    if vectors is not None:
        if len(vectors) != len(rows):
            raise SystemExit(f"{len(vectors)} vectors for {len(rows)} rows")
        vecs = np.asarray(vectors, dtype=np.float16)
    else:
        old = {}
        if (index_dir / "dense.npy").exists() and (index_dir / "dense-keys.json").exists():
            try:
                prev = json.loads((index_dir / MANIFEST).read_text()).get("embedder")
                if prev == embedder_name:
                    old_keys = json.loads((index_dir / "dense-keys.json").read_text())
                    old_vecs = np.load(index_dir / "dense.npy")
                    old = {k: old_vecs[i] for i, k in enumerate(old_keys) if i < len(old_vecs)}
            except Exception:
                old = {}
        todo = [i for i, k in enumerate(keys) if k not in old]
        vecs = None
        if todo:
            emb = embedder_factory()
            log(f"embedding {len(todo)} passages ({len(rows) - len(todo)} reused) with {emb.label} ...")
            parts, step = [], max(embed_batch * 8, 64)
            for s in range(0, len(todo), step):
                part = [rows[i] for i in todo[s:s + step]]
                parts.append(emb.documents(part, batch=embed_batch))
                done = min(s + step, len(todo))
                rate = done / max(time.time() - t2, 1e-6)
                log(f"  {done}/{len(todo)} passages ({rate:.1f}/s)")
            out = np.concatenate(parts, axis=0)
            vecs = np.zeros((len(rows), out.shape[1]), np.float16)
            for j, i in enumerate(todo):
                vecs[i] = out[j]
            embedded = len(todo)
        for i, k in enumerate(keys):
            if k in old:
                if vecs is None:
                    vecs = np.zeros((len(rows), old[k].shape[0]), np.float16)
                vecs[i] = old[k]
    embed_s = time.time() - t2
    with open_private(index_dir / "dense.npy", "wb") as f:
        np.save(f, vecs.astype(np.float16))
    write_private(index_dir / "dense-keys.json", json.dumps(keys))
    log(f"dense index: {vecs.shape[0]} x {vecs.shape[1]} ({embed_s:.1f}s)")
    manifest = {
        "llavrag": __version__, "format": FORMAT, "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "sources": [], "files": [], "skipped": [], **(extra or {}),
        "passages": len(rows), "chunks": chunks, "chunk_chars": MAX_CHUNK_CHARS, "cjk": cjk, "embedder": embedder_name,
        "embedded": embedded, "embed_s": round(embed_s, 1), "build_s": round(time.time() - t0, 1),
    }
    write_private(index_dir / MANIFEST, json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest


class Index:
    """A built index opened for search: the core's LexIndex (chunks, BM25), corpus rows and dense vectors."""

    def __init__(self, index_dir: Path, *, title_weight: float = 3.0):
        if not (index_dir / MANIFEST).exists():
            raise SystemExit(f"no llavRAG index at {index_dir}; run `llavrag index <folder>` first")
        self.dir = index_dir
        self.manifest = json.loads((index_dir / MANIFEST).read_text())
        if self.manifest.get("format", 2) < FORMAT or not (index_dir / "lex.sqlite").exists():
            raise SystemExit(f"the index at {index_dir} was built by llavrag {self.manifest.get('llavrag', '0.2')}; "
                             f"llavrag {__version__} uses a new lexical index. Run `llavrag index` on the same folder again "
                             "(unchanged passages keep their dense vectors).")
        self.rows = json.loads((index_dir / "corpus.json").read_text(encoding="utf-8"))
        self.lex = lexical.LexIndex(index_dir / "lex.sqlite", title_weight=title_weight)
        if self.lex.meta["docs"] != len(self.rows):
            raise SystemExit(f"index is inconsistent: lex.sqlite has {self.lex.meta['docs']} documents, corpus.json "
                             f"{len(self.rows)} rows; run `llavrag index` again")
        self.vectors = np.load(index_dir / "dense.npy").astype(np.float32)
        self._src_chunks = None

    def _by_source(self) -> dict:
        if self._src_chunks is None:
            groups: dict = {}
            for cid in sorted(self.lex.chunks):
                doc = self.lex.chunks[cid]["doc"]
                key = self.rows[doc].get("source") if 0 <= doc < len(self.rows) else None
                groups.setdefault(key, []).append(cid)
            self._src_chunks = groups
        return self._src_chunks

    def describe(self, chunk_id: int) -> dict:
        """Passage fields of one chunk: passage_id (= chunk id), corpus_row, title, source, page, line, heading, text."""
        ch = self.lex.chunks[int(chunk_id)]
        meta = self.rows[ch["doc"]] if 0 <= ch["doc"] < len(self.rows) else {}
        out = {"passage_id": ch["id"], "corpus_row": ch["doc"], "title": ch["title"], "source": meta.get("source"),
               "page": meta.get("page"), "heading": meta.get("heading") or None, "text": ch["text"]}
        if meta.get("line") is not None:
            out["line"] = meta["line"]
        return out

    def passage(self, chunk_id: int) -> dict | None:
        if int(chunk_id) not in self.lex.chunks:
            return None
        out = self.describe(chunk_id)
        same = self._by_source().get(out["source"], [out["passage_id"]])
        pos = same.index(out["passage_id"]) if out["passage_id"] in same else -1
        out["previous_id"] = same[pos - 1] if pos > 0 else None
        out["next_id"] = same[pos + 1] if 0 <= pos < len(same) - 1 else None
        return out

    def close(self):
        pass
