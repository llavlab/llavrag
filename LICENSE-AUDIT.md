# Licence audit: llavRAG 4B judge and this package (llavrag 0.3.0)

This document records where the 4B judge's training data comes from and under which licences. It is a provenance
record, not legal advice. "Allowed" below means that the stated licence does not forbid releasing model weights for
commercial use.

## What llavrag 0.3.0 ships or downloads

| Item | How it reaches the user | Licence |
|---|---|---|
| Package code (`src/llavrag`, including the retrieval core `src/llavrag/core`) | wheel / sdist | Apache-2.0, copyright 2026 LLav Lab. All code is our own; nothing is vendored. |
| Example documents (`examples/docs`) | sdist | Written for this package (fictional company), Apache-2.0. |
| Test data (`tests/data/musique-dev10`) | sdist only | MuSiQue dev q0-9 paragraphs: CC BY 4.0 (text from Wikipedia, CC BY-SA). Attribution in `tests/data/README.md` and `NOTICE`. |
| Qwen3-Embedding-4B | downloaded by `llavrag download` from Hugging Face (pinned commit, sha256-checked) | Apache-2.0, unmodified, not redistributed by us. |
| llavRAG judge 4B (`llavrag-judge-4b-lic-r1200`) | downloaded by `llavrag download` from huggingface.co/llavapp/llav-4b (sha256-checked against the manifest) | Apache-2.0; base Qwen3-Reranker-4B (Apache-2.0). Training data below. |
| Python dependencies | installed by pip from PyPI | numpy (BSD-3-Clause), transformers (Apache-2.0), safetensors (Apache-2.0), pypdf (BSD-3-Clause), mcp (MIT), mlx / mlx-lm (MIT, Apple Silicon), torch (BSD-3-Clause), accelerate (Apache-2.0); optional jieba (MIT), bitsandbytes (MIT), pytest (MIT). Their transitive dependencies keep their own licences. |
| SQLite / FTS5 | Python's standard library | Public domain; only the built-in `bm25()` function is used, no SQLite code is copied. |
| 27B judge (the paper's deep tier) | not shipped | Not released. |

## Summary

| Item | Licence status |
|---|---|
| **Package code** (this repository) | Apache-2.0, copyright 2026 LLav Lab. No third-party code is vendored. The source tree contains no model weights. |
| **Qwen3-Embedding-4B** | Apache-2.0. Used unmodified; you download it from Hugging Face. |
| **Research checkpoint** (the 4B judge of earlier internal evaluations) | Every training source allows commercial release of derived weights except two in the general stage: **SST-2** (no licence found) and **twitter-financial-news-sentiment** (tweet text). Five sources are ShareAlike (caveat 1). Not distributed. |
| **Licence-clean checkpoint** (`llavrag-judge-4b-lic-r1200`, the judge this package downloads and the judge of the v0.3 results) | Retrained from the general stage on, with the same recipe and seeds, **without SST-2 and twitter-financial-news-sentiment** (removed from both the training and the validation files). Released under Apache-2.0. |

The model card and the README state which checkpoint `llavrag download` fetches.

**Full per-question decision traces** are not part of this package and have not been released; if released, they
will be licensed **CC BY-SA 4.0**, not Apache-2.0, because they quote dataset text: HotpotQA (CC BY-SA 4.0), Wikipedia
(CC BY-SA), MuSiQue (CC BY 4.0), 2WikiMultihopQA (Apache-2.0). The fresh-2 data record published with the paper
(question and gold-passage identifiers and per-question rankings, no text) is licensed **CC BY 4.0**.

## Training lineage of the judge

| Stage | What | Training data |
|---|---|---|
| base | Qwen/Qwen3-Reranker-4B | (upstream) |
| s1 listwise | listwise retrieval LoRA, 1,750 steps | 74,104 MuSiQue *training* rows with BM25 hard negatives, 31,667 further MuSiQue *training* rows, 16,442 HotpotQA + 2WikiMultihopQA *training* rows |
| s2 soup | mean of checkpoints 250 / 1250 / 1750, merged | none |
| s3 general | LoRA r16, 1,000 steps | general decision mix (sources below; the licence-clean checkpoint drops SST-2 and the financial tweets); a validation split of the same sources chose the step |
| s4 calibration | Platt scaling used while generating states | MuSiQue train q700-749 (held out from training) |
| s5 states | on-policy expansion-loop states produced by the s3 judge itself | MuSiQue train q0-699, gold `is_supporting` labels |
| s6 rounds | LoRA, 1,200 steps | 2,099 groups / 253,969 items from s5 (training: 1,949 groups, questions 0-649; validation: 150 groups, questions 650-699, used for checkpoint selection and the Platt fit) |
| s7/s8 | checkpoint choice (600 vs 1,200) and the shipped `calib.json` | MuSiQue train q650-699 / q650-679 (held out) |

- **Labels.** Labels are dataset gold or come from our own programmatic pipeline. No label comes from an external or hosted model.
- **No evaluation questions.** No evaluation question of the benchmark subsets (questions 0-999 of MuSiQue, 2WikiMultihopQA and HotpotQA) and no MuSiQue-fresh question is in any training file of the licence-clean checkpoint (general stage and on-policy rounds data re-audited after the retrain): exact question matches 0, 13-gram question matches 0.

**General-stage rows (research checkpoint):**

| Source | Rows | Source | Rows |
|---|---|---|---|
| MNLI | 23,850 | SST-2 | 11,850 |
| retrieval (MuSiQue train) | 19,850 | Civil Comments | 11,850 |
| FEVER | 19,847 | SNLI | 7,850 |
| CLINC150 | 15,850 | toxic_conversations | 7,780 |
| Banking77 | 13,850 | BoolQ | 6,956 |
| | | financial tweets | 6,052 |

The licence-clean checkpoint drops SST-2 and the financial tweets: 127,683 instead of 145,585 training rows.

## Per-source licences

| Source (exact copy used) | Stage | Licence | NC | SA | Commercial weights release | Notes |
|---|---|---|---|---|---|---|
| Qwen/Qwen3-Reranker-4B | base | Apache-2.0 | no | no | **allowed** | Apache text shipped; modifications stated in NOTICE |
| Qwen/Qwen3-Embedding-4B | run time | Apache-2.0 | no | no | **allowed** | Not modified, not redistributed |
| MuSiQue train (StonyBrookNLP) | s1, s3 (retrieval rows), s4-s8 | CC BY 4.0 | no | no | **allowed** (attribution) | Paragraphs are Wikipedia text (caveat 2) |
| HotpotQA distractor train | s1 (1,000 q) | CC BY-SA 4.0 | no | **yes** | allowed | Caveat 1 |
| 2WikiMultihopQA train (via HF mirror `xanhho/2WikiMultihopQA`) | s1 (1,000 q) | Apache-2.0 (Alab-NII repository) | no | no | **allowed** | Wikipedia/Wikidata text (caveat 2) |
| MNLI `nyu-mll/multi_nli` | s3 | OANC (unrestricted) + fiction: one work CC BY-SA 3.0, two CC BY 3.0, rest US public domain | no | partly | allowed | Small SA share |
| SNLI `stanfordnlp/snli` | s3 | CC BY-SA 4.0 | no | **yes** | allowed | Caveat 1 |
| BoolQ `google/boolq` | s3 | CC BY-SA 3.0 | no | **yes** | allowed | Caveat 1 |
| FEVER `copenlu/fever_gold_evidence` | s3 | CC BY-SA 3.0 (FEVER/Wikipedia terms); the card's GPL-3.0 refers to their code | no | **yes** | allowed | Caveat 1 |
| SST-2 `stanfordnlp/sst2` | s3, research checkpoint only (not in the shipped judge) | **none found** (HF: "unknown"; Rotten Tomatoes snippets via Pang & Lee, no grant) | ? | ? | **unclear** | Removed from the licence-clean checkpoint |
| Civil Comments `google/civil_comments` | s3 | CC0-1.0 | no | no | **allowed** | |
| `SetFit/toxic_conversations_50k` | s3 | Civil Comments text from Jigsaw Unintended Bias in Toxicity Classification, CC0 (stated on TFDS / `google/jigsaw_unintended_bias`) | no | no | **allowed** | Not ToxicChat (`lmsys/toxic-chat`, CC BY-NC 4.0), which is not used anywhere |
| CLINC150 `clinc/clinc_oos` (plus) | s3 | CC BY 3.0 | no | no | **allowed** (attribution) | |
| Banking77 `PolyAI/banking77` | s3 | CC BY 4.0 | no | no | **allowed** (attribution) | |
| `zeroshot/twitter-financial-news-sentiment` | s3, research checkpoint only (not in the shipped judge) | MIT (dataset card) | no | no | allowed by the card | The text is tweets; the platform's terms restrict redistribution and training. Removed from the licence-clean checkpoint |
| ANLI `facebook/anli` | **not trained on** | CC BY-NC 4.0 | yes | no | n/a | Used only in an evaluation bench; excluded from training on purpose |
| Benchmark evaluation subsets | **not trained on** | — | | | n/a | See "No evaluation questions" above |

## Caveats

1. **ShareAlike and weights.** SNLI, BoolQ, FEVER, HotpotQA and a slice of MNLI are BY-SA.
   - The law has not settled whether trained weights are an "adaptation" of a dataset. The common reading is that they are not, and commercial releases of NLI/QA models trained on these sets are widespread.
   - The model card lists every BY-SA source with attribution.
2. **Wikipedia text.** MuSiQue, HotpotQA, 2WikiMultihopQA, BoolQ and FEVER all reuse Wikipedia paragraphs, which are CC BY-SA. Caveat 1 therefore also touches the CC BY and Apache sources.
3. **Kaggle terms (Jigsaw).** CC0 is stated on the Google-maintained mirrors. The Kaggle competition rules page could not be checked and may add terms.
4. **Mirrors.** 2WikiMultihopQA came from a Hugging Face mirror, not from the authors. The upstream licence (Apache-2.0) is the one that applies.
5. **Calibration and selection data** come from the MuSiQue train split (CC BY 4.0) only.

## Model card attribution block

> Fine-tuned from Qwen3-Reranker-4B (Apache-2.0, Alibaba Cloud). Training data: MuSiQue (CC BY 4.0, Trivedi et al.
> 2022); HotpotQA (CC BY-SA 4.0, Yang et al. 2018); 2WikiMultihopQA (Apache-2.0, Ho et al. 2020); MultiNLI (OANC /
> CC BY-SA 3.0 / CC BY 3.0, Williams et al. 2018); SNLI (CC BY-SA 4.0, Bowman et al. 2015); BoolQ (CC BY-SA 3.0, Clark
> et al. 2019); FEVER (CC BY-SA 3.0, Thorne et al. 2018); Civil Comments and Jigsaw Unintended Bias (CC0); CLINC150
> (CC BY 3.0, Larson et al. 2019); Banking77 (CC BY 4.0, Casanueva et al. 2020). Labels are dataset gold only; no
> model-generated labels. This licence-clean checkpoint does not use SST-2 or twitter-financial-news-sentiment (an
> earlier internal research checkpoint used both in its general stage). fresh-2 data record released with the paper
> (identifiers and scores, no text): CC BY 4.0; full per-question decision traces are not yet released (CC BY-SA 4.0 if
> released).

## How this was checked

These were verified against the training-data manifests (source files and sha256), the scripts that built the general mix (per-source caps, ANLI excluded), the exact parquet sources, the adapter configurations of each stage and the contamination scans, in November 2026.

The licences come from the Hugging Face dataset cards and the upstream sources: papers, GitHub repositories, fever.ai and TFDS.
