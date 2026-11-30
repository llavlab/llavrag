# Parity with the retrieval core's reference runner

Checks that the package (`llavrag.search.run_question`: the core engine + the in-process 4B judge + the in-process
dense search) reproduces the core's reference runner (`python -m llavrag.core.run`: the same engine, with its HTTP judge
and dense clients talking to the 4B judge server and the dense server).

| file | what it does |
|---|---|
| `make_bench_index.py` | builds a package index over a benchmark corpus (`{ds}_corpus.json`) with imported corpus vectors; `--check-lex` compares the lexical index with the reference one |
| `run_package.py` | runs the package's standard tier over benchmark questions (rows with every judge state) |
| `compare_core.py` | per question: top-10 document set and order, judged chunk set, max \|Δp\| over all judged probabilities and over the top-30 window |
| `cuda_check.sh` | clean install + tests + examples + MCP + MuSiQue dev q0-19 on one NVIDIA GPU |

A CPU-only equivalence test of the boundary (the core's own HTTP clients against stub servers vs the package in
process, 10 questions: identical requests, ranking, window and trace) is part of the unit tests
(`tests/test_smoke.py::test_boundary_equals_core_http_clients`).

## Results (2026-11-29, Apple M5 Max 128 GB)

Questions: HotpotQA dev q0-19 and MuSiQue dev q0-19 (development questions of the benchmark subsets; eval-only data).
Both sides use the same machine, the same licence-clean 4B judge weights (`llavrag-judge-4b-lic-r1200`, MLX fp16,
forward batch 8), the same Qwen3-Embedding-4B and the same corpus vectors (imported with `make_bench_index.py`), and
the frozen v0.3 configuration (`r2_restale`, wording "none"). The reference ran `python -m llav_retrieve.run` (the
same core code; the package's copy in `src/llavrag/core` differs from it only in `net.py`, where an internal network
header was removed, in `judge.py`, which now uses the judge URL exactly as given, in `lexical.py`, which opens SQLite
with `trusted_schema` off, and in docstrings; see `tests/test_smoke.py`) at concurrency 1 against freshly started judge and dense servers with empty caches.

The lexical index built by the package equals the reference index: chunks, titles and token columns are identical
for both corpora (11,656 and 9,850 chunks; `--check-lex`).

| package configuration | dataset | top-10 set identical | top-10 order identical | judged chunk sets identical | max \|Δp\| all judged | max \|Δp\| top-30 |
|---|---|---|---|---|---|---|
| default on a Mac: MLX judge + MLX query embedder | HotpotQA | 20/20 | 20/20 | 15/20 | 9e-6 | 2e-6 |
| default on a Mac: MLX judge + MLX query embedder | MuSiQue | 20/20 | 20/20 | 17/20 | 2e-6 | 0 |
| MLX judge + `--embed-device mps` (PyTorch MPS query embedder = the reference recipe) | HotpotQA | 20/20 | 20/20 | 20/20 | 0 | 0 |
| MLX judge + `--embed-device mps` | MuSiQue | 20/20 | 20/20 | 20/20 | 0 | 0 |

Probabilities are compared at the core's logging precision (6 decimals); "0" means identical at that precision.

Re-run on 2026-11-30 after the security fixes (control-token removal in the judge and embedder inputs, among others):
in both package configurations every row equals the 2026-11-29 package run (top-10, every judged probability, the
window and the trace) on all 40 questions, so the table above is unchanged.

- With the reference query embedder the package is **exact**: same chunks judged in every round, same probabilities,
  same rankings on all 40 questions.
- With the default MLX query embedder, query vectors differ from the PyTorch reference only by fp16 rounding. On 8 of
  40 questions this swaps one or two dense candidates at the margin, for example the 20th next-hop hit (23 differing judged entries in total); those
  candidates got p <= 0.003 and none reached the top 10. The changed request composition moves other probabilities
  by at most 9e-6. Top-10 sets and orders are identical on all 40 questions.
- Recall on these 40 questions is identical for the reference and the package: HotpotQA R@10 97.5 / AE@10 95.0,
  MuSiQue R@10 88.33 / AE@10 70.0 (20 questions each: for checking only, not a benchmark result).

How it was run (paths of the machine used):

```bash
# reference: judge server (MLX, batch 8) + dense server (PyTorch MPS) on free ports, then the core runner
python -m llav_retrieve.run --dataset hotpotqa --data-dir data/dev --index index/hotpotqa.sqlite --out ref/hotpotqa.jsonl \
  --start 0 --limit 20 --judge-url http://127.0.0.1:18471 --judge-cache ref/hj.jsonl --dense-url http://127.0.0.1:18472 \
  --dense-cache ref/hd.jsonl --concurrency 1 --config '{"r2_restale": true}'
# package
python -I tests/parity/make_bench_index.py data/dev hotpotqa idx/hotpotqa --vectors dense/index/hotpotqa-4b.npy \
  --check-lex index/hotpotqa.sqlite
python -I tests/parity/run_package.py --index idx/hotpotqa --data-dir data/dev --dataset hotpotqa --out pkg/hotpotqa.jsonl \
  [--embed-device mps]
python tests/parity/compare_core.py ref/hotpotqa.jsonl pkg/hotpotqa.jsonl
```

## NVIDIA RTX 3060 12 GB (2026-11-29, `cuda_check.sh`)

Linux under WSL2 (16 GB RAM for Linux, driver 591.86), torch 2.15.0 + CUDA 13.2, transformers 5.24.1, GPU0 only.
Passed (rc 0): fresh venv + wheel install (4.3 s), unit tests from the sdist, `llavrag info`, index + search on
`examples/docs`, the MCP server answering tool calls, indexing the MuSiQue dev corpus with the package's CUDA embedder
(11,656 passages, 11.9 passages/s).

- **Judge weights**: built on that machine's CPU from the same training checkpoints with `scripts/build_judge_weights.py`.
  The file's sha256 differs from the release manifest (bf16 rounding of the CPU merge on a different CPU), so this run
  used the local build. Release users download the manifest's file.
- **Placement chosen**: judge fp16 (batch 8) on the GPU; the embedder is swapped onto the GPU for each query batch
  (fp16). That means 4 model loads per question: the embedder before R0 and before R2, the judge after each.
- **MuSiQue dev q0-12** (the run stopped after 13 of 20 questions because that machine's Windows memory commit ran
  low, a host-specific limit): median 64.9 s per question (53.8-87.3 s; mean judge 42.5 s, of which ~16 s are the two
  judge reloads; mean dense 25.1 s, almost all embedder loading). Model load at start 15.3 s.
- **Agreement with the Mac rows on the same 13 questions** (different backend, a locally built judge file and corpus
  vectors embedded on CUDA): R@10 82.05 / AE@10 53.85 on CUDA, the Mac package and the Mac reference alike; no question
  with a different R@10; top-10 sets identical on 11/13 (mean overlap 9.85/10).
