#!/usr/bin/env python3
"""Maintainer tool: rebuild the llavRAG standard-tier judge weights from the training-lineage pieces, on CPU, in bf16.

    base  Qwen/Qwen3-Reranker-4B (Apache-2.0, bf16)
      + soupC-clean      (MLX-layout LoRA, merged with mlx_lm-fuse rounding)      = round0-clean
      + general stage    (PEFT LoRA r16/alpha32, merge_and_unload)                = llav-0.5-general-lic
      + rounds ckpt-1200 (MLX-layout LoRA, mlx_lm-fuse rounding)                 = the served licence-clean judge
    -> <out>/model.safetensors (bf16, Qwen3ForCausalLM) + tokenizer files + calib.json + MANIFEST.json

This is the same chain as training (soup merge at load, merge_and_unload of the general stage, the rounds adapter as
served), replayed on CPU. With --save-general, the intermediate general-clean file is compared with the sha256 recorded
by the training run (<lineage>/models/llav-0.5-general-clean/SHA256SUMS).
Paths: --lineage (or $LLAVRAG_LINEAGE) is the folder with the training run's runs/ and models/; --base (or
$LLAVRAG_BASE_MODEL) a local copy of Qwen/Qwen3-Reranker-4B.

To swap in another judge later (e.g. a retrained P1 judge), produce the same layout (HF Qwen3 safetensors + calib.json)
and point llavrag at it with LLAVRAG_JUDGE_PATH or a new weights manifest; nothing in the package is tied to this lineage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch

PROJ = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "chat_template.jinja", "generation_config.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def get_module(root, dotted):
    m = root
    for part in dotted.split("."):
        m = getattr(m, part)
    return m


def merge_mlx_bf16(model, adapter_dir: Path) -> int:
    """mlx_lm fuse rounding (same as rag4b-v2 qwen3_prefix.merge_lora_weights(mode='mlx-bf16'))."""
    from safetensors.torch import load_file
    sd = load_file(str(adapter_dir / "adapters.safetensors"))
    scale = float(json.loads((adapter_dir / "adapter_config.json").read_text())["lora_parameters"]["scale"])
    paths = sorted({k.rsplit(".", 1)[0] for k in sd})
    with torch.no_grad():
        for path in paths:
            lin = get_module(model, path)
            a, b = sd[f"{path}.lora_a"], sd[f"{path}.lora_b"]
            lb = (scale * b.float().T).to(torch.bfloat16).float()
            la = a.float().T.to(torch.bfloat16).float()
            lin.weight.copy_(lin.weight + (lb @ la).to(lin.weight.dtype))
    return len(paths)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--lineage", type=Path, default=Path(os.environ.get("LLAVRAG_LINEAGE", "lineage")))
    c4 = pre.parse_known_args()[0].lineage
    ap.add_argument("--lineage", type=Path, default=c4, help="training-run folder with runs/ and models/ ($LLAVRAG_LINEAGE)")
    ap.add_argument("--base", type=Path, default=Path(os.environ.get("LLAVRAG_BASE_MODEL", "models/qwen3-reranker-4b")))
    ap.add_argument("--soup", type=Path, default=c4 / "runs/soupC-clean")
    ap.add_argument("--general", type=Path, default=c4 / "runs/general-clean/best")
    ap.add_argument("--rounds", type=Path, default=c4 / "runs/rounds-v1-clean/ckpt-0001200")
    ap.add_argument("--general-sha", type=Path, default=c4 / "models/llav-0.5-general-clean/SHA256SUMS")
    ap.add_argument("--save-general", type=Path, default=None, help="also write the intermediate general-clean model")
    ap.add_argument("--general-merged", type=Path, default=None,
                    help="start from an already merged llav-0.5-general-clean directory "
                         "(<lineage>/models/llav-0.5-general-clean) and only merge --rounds")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="llavrag-judge-4b-lic-r1200")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not a.general_merged:
        from peft import PeftModel

    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    general_sha = None
    if a.general_merged:
        tok = AutoTokenizer.from_pretrained(a.general_merged, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(a.general_merged, dtype=torch.bfloat16, local_files_only=True)
        model.config.use_cache = False
        a.base = a.general_merged  # tokenizer files are copied from here
        print(f"loaded merged general-clean {a.general_merged} in {time.time() - t0:.0f}s", flush=True)
    else:
        tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)  # local files only: nothing is downloaded
        model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, local_files_only=True)
        model.config.use_cache = False
        print(f"loaded base {a.base} in {time.time() - t0:.0f}s", flush=True)
        n = merge_mlx_bf16(model, a.soup)
        print(f"merged soupC-clean into {n} matrices (mlx_lm fuse rounding) -> round0-clean", flush=True)
        model = PeftModel.from_pretrained(model, str(a.general), is_trainable=False)
        model = model.merge_and_unload()
        print("merged general-clean PEFT LoRA (merge_and_unload) -> llav-0.5-general-clean", flush=True)
    if a.save_general and not a.general_merged:
        a.save_general.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(a.save_general, safe_serialization=True)
        tok.save_pretrained(a.save_general)
        general_sha = sha256(a.save_general / "model.safetensors")
        want = a.general_sha.read_text().split()[0] if a.general_sha.exists() else None
        print(f"general-clean model.safetensors sha256 {general_sha} (recorded: {want}) -> "
              f"{'IDENTICAL' if want == general_sha else 'differs'}", flush=True)
    n = merge_mlx_bf16(model, a.rounds)
    print(f"merged rounds-v1-clean ckpt-1200 into {n} matrices (mlx_lm fuse rounding) -> judge", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = False
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    for f in TOKENIZER_FILES:
        if (a.base / f).exists() and not (a.out / f).exists():
            shutil.copy(a.base / f, a.out / f)
    shutil.copy(a.rounds / "calib.json", a.out / "calib.json")
    files = []
    for p in sorted(a.out.iterdir()):
        if p.is_file() and p.name != "MANIFEST.json":
            files.append({"path": p.name, "size": p.stat().st_size, "sha256": sha256(p)})
    manifest = {
        "name": a.name,
        "kind": "judge",
        "format": "hf-qwen3-causal-lm-bf16",
        "lineage": "Qwen/Qwen3-Reranker-4B + soupC-clean (mlx-bf16) + general-clean (PEFT merge) + rounds-v1-clean "
                   "ckpt-1200 (mlx-bf16); clean lineage (2026-11-21), see LICENSE-AUDIT.md",
        "calib": "calib.json",
        "general_clean_sha256": general_sha,
        "inputs": {k: str(v) for k, v in (("base", a.base), ("soup", a.soup), ("general", a.general), ("rounds", a.rounds))},
        "files": files,
        "built": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }
    (a.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {a.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
