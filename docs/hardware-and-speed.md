# Hardware and speed

Reference for llavRAG local 0.3. The [README](../README.md#hardware-and-speed) has the summary; this page has where the
models run and every measurement. All times depend on the hardware and on what else runs on it; each table names both.

## Verified hardware (2026-11-29)

| hardware | backend and placement | verified |
|---|---|---|
| Apple M5 Max, 128 GB unified memory | MLX; judge (fp16, batch 8) and embedder (fp16) both on the GPU | clean install from the wheel, index, search, MCP server; identical top-10 to the reference implementation of the retrieval core on 40 development questions (`tests/parity/README.md`) |
| NVIDIA RTX 3060 12 GB (Linux under WSL2, 16 GB RAM for Linux) | CUDA; judge fp16 (batch 8) on the GPU; the embedder does not fit beside it and is *swapped* onto the GPU for each query batch (fp16) | clean install from the wheel, unit tests, index, search, MCP server. Search took about a minute per question in our test (median 65 s on 13 MuSiQue dev questions), most of it spent reloading the two models for the swap |

Both models stay on the GPU only when it has room for two fp16 4B models plus the judge's working memory (more than
16 GB). For interactive use, pick a machine where both stay resident, such as the Mac above or an NVIDIA GPU with more
than 16 GB (for example a 24 GB card; not verified for this release). On smaller cards, the embedder runs on the CPU
when the machine has about 19 GB of free RAM (not verified for this release), and is swapped otherwise, as on the
RTX 3060 above. Other configurations have not been verified. `llavrag info` shows what the automatic placement would
choose on your machine. The CPU backend works for tiny tests only.

## Where the models run

The judge and the embedder are two 4B models, about 8 GB each in fp16. `llavrag index` loads only the embedder.
`llavrag search` and `llavrag mcp` put the judge on the GPU, and the embedder joins it if memory allows. Otherwise the
embedder runs on the CPU (it only embeds a few short queries per question) or is *swapped*: it takes the GPU only for
each question's query batch while the judge is unloaded. 8-bit weights are a last resort when even one fp16 model does
not fit (NVIDIA: `pip install 'llavrag[cuda8bit]'`). `llavrag info` prints the placement it would choose; every choice
can be forced with the placement flags (`--judge-device`, `--embed-device`, `--judge-bits`, `--embed-bits`,
`--cpu-dtype`).

## Speed: Apple M5 Max

Apple M5 Max (128 GB), MLX backend, fp16, one question at a time.

Clean measurement (2026-11-29, idle machine, cold caches, MuSiQue dev questions 0-49, 11,656-passage corpus):
**median 12.9 s per question (p90 16.7 s)**, of which the 4B judge is 12.6 s. This run used the reference
implementation of the same frozen core (the package's parity target), not the package itself. Per-question time
drifted from about 9 s (first ten questions) to about 15 s (last ten) during the run; all 50 are reported. The package
has not been timed separately on an idle machine. In the parity runs (below), which shared the GPU with other jobs,
the package took a median 31.8 s (MuSiQue) and 32.4 s (HotpotQA) per question, and the reference 30.5 s and 29.4 s on
the same 20 dev questions each, so the package may be somewhat slower than 12.9 s.

Earlier measurements below were taken while other jobs shared the same GPU (a 4B judge serving three parallel clients
and a 27B model), so treat them as upper bounds.

| workload | measured |
|---|---|
| model load, files in the OS cache | 2-10 s |
| `llavrag index examples/docs` (5 files, 9 passages), end to end | 5.1 s |
| indexing 197 Wikipedia paragraphs (MuSiQue dev sample) | 13.7 passages/s |
| indexing 178 source-code chunks (`--code`, experimental) | 8.3 passages/s |
| search on `examples/docs` (9 passages) | 2.6-3.4 s per question (first question after loading: 9.2 s) |
| search, 20 HotpotQA dev questions (9,811-passage corpus, ~296 judgments per question) | median 32.4 s per question |
| search, 20 MuSiQue dev questions (11,656-passage corpus, ~318 judgments per question) | median 31.8 s per question |

The judge takes about 97% of search time. Search time follows the number of judgments per question (about 300 on the
benchmark corpora, fewer on small folders), not the corpus size directly.

## Speed: NVIDIA RTX 3060 12 GB

CUDA, Linux under WSL2, measured on 2026-11-29 with the embedder swapped (see above):

| workload | measured |
|---|---|
| indexing 11,656 Wikipedia paragraphs (MuSiQue dev corpus) | 11.9 passages/s (984 s) |
| search, 13 MuSiQue dev questions (11,656-passage corpus, ~262 passages judged per question) | median 64.9 s per question (53.8-87.3 s) |
