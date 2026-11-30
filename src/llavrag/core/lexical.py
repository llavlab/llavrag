"""Lexical index (own code): SQLite FTS5 over our own normalised tokens, ranked with FTS5's built-in bm25() (public domain).

Schema (one SQLite file per corpus):
  meta(key, value)                       corpus sha256, chunk size, tokenizer mode, counts
  chunks(id, doc, part, title, text)     id = chunk id (0..), doc = corpus index of the document
  lex  = fts5(title, body)               rowid = chunk id; columns hold space-joined tokens (already folded)
  lexv = fts5vocab(lex, 'row')           document frequency per term (for tf-idf feedback terms)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
from collections import Counter
from pathlib import Path

from .chunk import split_text
from .text import tokens

SCHEMA_VERSION = 1


def corpus_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_PAREN = re.compile(r"\s*\([^()]*\)\s*$")
_TWORD = re.compile(r"[^\W_]+", re.UNICODE)


def norm_title(title: str) -> str:
    return " ".join(_TWORD.findall((title or "").lower()))


def build(corpus: list[dict], db_path: str | Path, *, corpus_sha: str, max_chars: int = 2048, cjk: str = "bigram") -> None:
    db_path = Path(db_path)
    tmp = db_path.with_name(db_path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    con.execute("PRAGMA trusted_schema=OFF")  # never run functions or virtual tables named by the database schema
    con.executescript("""
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE chunks(id INTEGER PRIMARY KEY, doc INTEGER, part INTEGER, title TEXT, text TEXT);
        CREATE VIRTUAL TABLE lex USING fts5(title, body, tokenize = 'unicode61 remove_diacritics 0');
        CREATE VIRTUAL TABLE lexv USING fts5vocab(lex, 'row');
    """)
    cid = 0
    rows, lrows = [], []
    for doc, item in enumerate(corpus):
        title = str(item.get("title") or "")
        ttoks = " ".join(tokens(title, cjk))
        for part, text in enumerate(split_text(str(item.get("text") or ""), max_chars)):
            rows.append((cid, doc, part, title, text))
            lrows.append((cid, ttoks, " ".join(tokens(text, cjk))))
            cid += 1
    con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?)", rows)
    con.executemany("INSERT INTO lex(rowid, title, body) VALUES (?,?,?)", lrows)
    meta = {"schema": SCHEMA_VERSION, "corpus_sha256": corpus_sha, "max_chars": max_chars, "cjk": cjk,
            "docs": len(corpus), "chunks": cid}
    con.executemany("INSERT INTO meta VALUES (?,?)", [(k, json.dumps(v)) for k, v in meta.items()])
    con.execute("INSERT INTO lex(lex) VALUES ('optimize')")
    con.commit()
    con.close()
    tmp.replace(db_path)


class LexIndex:
    """Read-only access; one SQLite connection per thread."""

    def __init__(self, db_path: str | Path, *, title_weight: float = 2.0):
        self.path = str(db_path)
        self.title_weight = float(title_weight)
        self._local = threading.local()
        con = self._con()
        self.meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
        self.cjk = self.meta["cjk"]
        self.chunks: dict[int, dict] = {}
        self.by_doc: dict[int, list[int]] = {}
        self.by_title: dict[str, list[int]] = {}
        for cid, doc, part, title, text in con.execute("SELECT id, doc, part, title, text FROM chunks ORDER BY id"):
            self.chunks[cid] = {"id": cid, "doc": doc, "part": part, "title": title, "text": text}
            self.by_doc.setdefault(doc, []).append(cid)
        for doc, cids in self.by_doc.items():
            title = self.chunks[cids[0]]["title"]
            keys = {norm_title(title)}
            stripped = _PAREN.sub("", title)
            if stripped != title:
                keys.add(norm_title(stripped))
            for k in keys:
                if k:
                    self.by_title.setdefault(k, []).extend(cids)
        self.n_rows = len(self.chunks)
        self.df = {term: cnt for term, cnt in con.execute("SELECT term, doc FROM lexv")}
        self._tok_cache: dict[int, Counter] = {}

    def _con(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
            con.execute("PRAGMA trusted_schema=OFF")  # an index directory may come from elsewhere
            self._local.con = con
        return con

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n_rows - df + 0.5) / (df + 0.5))

    def search(self, terms: list[str], k: int, exclude: set[int] | frozenset = frozenset()) -> list[tuple[int, float]]:
        """BM25 top-k chunk ids (score = -bm25, higher is better) for an OR query of the given terms."""
        terms = [t for t in dict.fromkeys(terms) if t]
        if not terms or k <= 0:
            return []
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
        limit = k + len(exclude)
        sql = "SELECT rowid, bm25(lex, ?, 1.0) AS s FROM lex WHERE lex MATCH ? ORDER BY s, rowid LIMIT ?"
        out = []
        for rowid, s in self._con().execute(sql, (self.title_weight, match, limit)):
            if rowid in exclude:
                continue
            out.append((rowid, -s))
            if len(out) >= k:
                break
        return out

    def chunk_terms(self, cid: int) -> Counter:
        c = self._tok_cache.get(cid)
        if c is None:
            ch = self.chunks[cid]
            c = Counter(tokens(ch["title"] + " " + ch["text"], self.cjk))
            if len(self._tok_cache) < 200000:
                self._tok_cache[cid] = c
        return c
