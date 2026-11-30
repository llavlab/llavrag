# Configuration

Reference for llavRAG local 0.3. Start with the [README](../README.md); this page lists the environment variables, the
judge backends and how to use other judge weights.

## Environment variables

| variable | default | |
|---|---|---|
| `LLAVRAG_HOME` | `~/.llavrag` | models, indexes, caches |
| `LLAVRAG_INDEX` | `default` | index name or path used when `--index` is not given |
| `LLAVRAG_DEVICE` | `auto` | `mlx`, `cuda`, `mps`, `cpu` |
| `LLAVRAG_JUDGE_PATH` / `LLAVRAG_EMBED_PATH` | none | use local model directories as they are (no download) |
| `LLAVRAG_JUDGE_URL` / `LLAVRAG_EMBED_URL` | built-in manifest | download base URL (`https://` or `file://`) |
| `LLAVRAG_JUDGE_MANIFEST` | built-in | a different judge checkpoint (see below) |
| `LLAVRAG_JUDGE` | `local` | judge backend (see below) |
| `LLAVRAG_JUDGE_API_KEY` | not set | bearer token for an HTTP judge backend |
| `LLAVRAG_MAX_FILE_MB` | `256` | size cap per input file when indexing (`--max-file-mb`) |

The retrieval settings are fixed to the frozen v0.3 configuration (`llavrag.search.default_config()`); in Python,
`Searcher(..., config_overrides={...})` changes them for experiments.

## Judge backends

`--judge` (or `LLAVRAG_JUDGE`) takes:

- `local`, the default: the 4B judge in process on MLX, CUDA or CPU;
- `local:/path/to/checkpoint`;
- `https://host/path`: a judge endpoint you run yourself that accepts the same JSON request (`state` +
  `questions`, the `noul` decision protocol); the request is POSTed to exactly that URL, with a bearer token from
  `LLAVRAG_JUDGE_API_KEY` if set. Plain `http://` is accepted only for `localhost`, `127.0.0.1` and `[::1]` (reach
  another machine through an SSH tunnel), and redirects are never followed;
- `plugin:NAME`: a factory registered under the Python entry-point group `llavrag.judges`.

A judge backend is any callable `backend(state, questions) -> {question_id: probability}`, where `state` is the JSON
state described in the README (`--log-states`) and each question carries a candidate's title and passage.

## Other judge weights

Any Hugging Face Qwen3 checkpoint fine-tuned from Qwen3-Reranker-4B with this prompt works, together with a
`calib.json` (Platt parameters `round0` and `rounds`). Write a manifest with
`python scripts/make_manifest.py DIR --name NAME --url BASE_URL > judge.json` and set `LLAVRAG_JUDGE_MANIFEST`, or set
`LLAVRAG_JUDGE_PATH=DIR`.
