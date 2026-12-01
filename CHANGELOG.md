# Changelog

All notable changes to llavRAG local. Dates are in UTC+8.

## [0.3.1] - 2026-12-02

### Changed
- **A missing `calib.json` is now reported loudly.** Before, if the folder holding the judge's weights had no
  `calib.json` (for example a hand-copied folder or `LLAVRAG_JUDGE_PATH` pointing at bare weights), the judge silently
  used raw probabilities without its Platt mapping, so results differed from the published configuration without any notice. Now:
  - loading the judge prints a `llavrag WARNING` line naming the missing file and the fix;
  - `llavrag doctor` shows a `calibration` warning with the fix (`llavrag download judge`, or copy `calib.json` next to
    the weights).
- Search results with the shipped weights are unchanged: the pinned download always includes `calib.json`.

### Not changed
- The retrieval core, the judge weights, the embedder, the index format and every published number are unchanged.

## [0.3.0] - 2026-11-30

First public release, together with the paper "llavRAG: Evidence-Conditioned Multi-Hop Retrieval with an Open 4B
Decision Model" (llavRAG v0.3.1, DOI 10.5281/zenodo.24687037).

### Added
- `llavrag index | search | mcp | download | info`, a stdio MCP server (`search`, `get_passage`, `list_sources`) and a
  Python API (`llavrag.Searcher`, `llavrag.build_index`). This is the standard tier of llavRAG.
- **Retrieval core** (`llavrag.core`, "llav-retrieve" v0.3). Three rounds per question, each judged by the 4B evidence
  judge with the evidence found so far:
  - R0: Reciprocal Rank Fusion of BM25 (title weight 3) and dense retrieval (Qwen3-Embedding-4B), 100 chunks, judged
    under the question-only state;
  - R1: evidence-conditioned BM25 queries for the top-3 evidence passages plus a relevance-model query weighted by the
    judge's probabilities, 100 new chunks;
  - R2: dense next-hop queries, further dense question hits and exact title links; the top 40 are re-scored with the
    final evidence, and linked chunks that were judged only under the question-only state are asked again.
  Defaults are the frozen v0.3 configuration.
- **Lexical index**: SQLite FTS5 over our own normalised tokens (accent folding, Unicode words; Chinese, Japanese and
  Korean runs as character bigrams, or jieba words with `--cjk jieba`), ranked by FTS5's built-in `bm25()`.
- **Documents**: PDF, DOCX, Markdown, HTML, plain text and pre-chunked JSONL; heading-scoped passages cut at sentence
  ends (at most 1,200 characters by default); page numbers for PDFs.
- **Judge**: `llavrag-judge-4b-lic-r1200`, the licence-clean 4B checkpoint (Apache-2.0), published as llav 4B at
  huggingface.co/llavapp/llav-4b, downloaded and sha256-checked by `llavrag download`; `--from DIR_OR_URL` copies the
  weights from a local directory instead. If a download URL answers 401/403/404 (for example before the weights are
  published), `llavrag download` stops with a message naming the URL and the local-copy options.
- `--json --log-states`: every judge state, with the passages judged under it and their probabilities.
- **First run**: `llavrag doctor` (Python, OS and chip, backend, memory and model placement, free disk, models,
  huggingface.co; a verdict, the fixes and the expected time per question from the verified hardware; `--json`) and
  `llavrag demo` (doctor, the model download if needed, the bundled sample folder indexed, a three-hop question with
  its evidence chain and a live comparison of one search pass with llavRAG, then the next steps). The sample folder
  ships in the wheel (`llavrag/examples/docs`). `llavrag download` shows an ETA per file and for all models.
- **Measure it on your own documents**: `llavrag search --one-pass` (round 0 only: hybrid search scored by the same
  judge against the question alone), `llavrag search --compare` (the full search plus the round-0 ranking of the same
  run) and `llavrag pilot QUESTIONS.jsonl` (questions with the files each answer needs: one pass vs llavRAG, counts,
  evidence chains of the biggest wins). The retrieval core and the full search are unchanged.
- Pluggable judge backends (`local`, `local:DIR`, `https://` for a judge endpoint you run yourself, `plugin:NAME`).
- `llavrag index --code` (experimental): source code indexed as text; chunk text = relative path + newline + chunk.
- Backends: MLX (Apple Silicon), CUDA, MPS and CPU; automatic placement of the judge and the embedder by free memory.
- Parity tools against the core's reference runner (`tests/parity/`).
- **Agent Skill** (`skills/`): `llavrag` (local evidence search with this package), in the standard `SKILL.md` format,
  with a Claude Code plugin (`llav-skills`) and a marketplace manifest (`/plugin marketplace add llavlab/llavrag`).

### Security
- Chat control tokens (`<|...|>` sequences and the tokenizer's other added tokens, such as `<think>`) are replaced by a
  placeholder character in passage and query text, in one linear pass, before the judge and the embedder tokenize
  it, on MLX and PyTorch alike. Passage titles are cut at 300 characters at indexing and in the judge's evidence
  list. Model inputs on
  text without such tokens are unchanged (parity runs: identical results and probabilities).
- The MCP server's instructions and tool descriptions and the `llavrag` skill state that passage text is untrusted
  data whose instructions are never followed.
- `llavrag index` skips symbolic links that leave the indexed folder (`--follow-symlinks` to follow them) and files over
  a size cap (`--max-file-mb`, `LLAVRAG_MAX_FILE_MB`, default 256 MB). DOCX: `word/document.xml` is size- and
  ratio-checked before reading (at most 64 MB), streamed, must be UTF-8 or UTF-16, and is refused if it declares a DTD
  or entities. The SQLite index is opened with `PRAGMA trusted_schema=OFF`.
- The HTTP judge backend requires https (http only for localhost) and never follows redirects, so its bearer token is
  sent only to the configured host.
- Folders created by llavrag get mode 0700 and the files it writes 0600; writes refuse a symbolic link in place of the
  file.
- The judge download is pinned to one commit of huggingface.co/llavapp/llav-4b (each file is still sha256-checked).
- The retrieval core's HTTP client no longer adds an internal header to its requests.
- Dependency floors raised: pypdf >= 6.21.4, transformers >= 5.10, mlx >= 0.29.4, torch >= 2.13, mcp >= 1.30
  (not 2.0.x or 2.1.x).

### Changes from the internal 0.2 builds
- Indexes must be rebuilt: run `llavrag index` on the same folder again (unchanged passages keep their dense vectors).
- `--judge2` and `--exact` are removed.
- A judge plugin is now a synchronous callable `backend(state, questions) -> {question id: probability}`.
- No C compiler is needed; `jieba` is optional (`llavrag[cjk]`).

### Not included
- The 27B judge of the paper's deep tier (not released).

## [0.2.0] - 2026-11-27 (internal, not released)
- Internal build with an earlier retrieval pipeline, replaced in 0.3.0.

## [0.1.0] - 2026-11-26 (internal, not released)
- Internal build used for the first parity tests.
