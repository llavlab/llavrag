#!/usr/bin/env python3
"""Package a llavRAG 4B judge checkpoint for download: a release folder (weights + LICENSE + NOTICE + model card +
PROVENANCE.json + SHA256SUMS), a manifest for `llavrag download` (LLAVRAG_JUDGE_MANIFEST or
src/llavrag/manifests/judge.json), and one uncompressed tarball with its own .sha256. Local only: uploads nothing.

  python scripts/package_weights.py --src DIR --name NAME --variant licence-clean|research --out DIR
         [--url BASE_URL] [--card-numbers numbers.json] [--paper-url URL] [--no-tar] [--skip-verify]

--src           a merged Hugging Face Qwen3 checkpoint fine-tuned from Qwen3-Reranker-4B, with calib.json
                (Platt parameters "round0" and "rounds"), e.g. the output of scripts/build_judge_weights.py
--variant       licence-clean: trained without SST-2 and twitter-financial-news-sentiment (the released judge);
                research: an earlier internal checkpoint, which used both (the card says so)
--url           base URL the files will be served from; default is a placeholder that `llavrag download` rejects
--card-numbers  JSON {"MuSiQue": {"R@5": .., "R@10": .., "AE@10": ..}, "2Wiki": {...}, "HotpotQA": {...}} with the
                standard-tier development accuracy of THIS checkpoint (otherwise the card says "pending")
Files in the release folder are hard links to --src when possible (no second 8 GB copy). MANIFEST.json of --src is not
shipped (it holds local build paths); PROVENANCE.json keeps its lineage and hashes.
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, re, shutil, sys, tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PLACEHOLDER_URL = "https://REPLACE-ME.invalid/llavrag/{name}"
REQUIRED = ("config.json", "calib.json", "tokenizer.json", "tokenizer_config.json")

DATA_COMMON = (
    "MuSiQue (CC BY 4.0, Trivedi et al. 2022); HotpotQA (CC BY-SA 4.0, Yang et al. 2018); 2WikiMultihopQA (Apache-2.0, "
    "Ho et al. 2020); MultiNLI (OANC / CC BY-SA 3.0 / CC BY 3.0, Williams et al. 2018); SNLI (CC BY-SA 4.0, Bowman et al. "
    "2015); BoolQ (CC BY-SA 3.0, Clark et al. 2019); FEVER (CC BY-SA 3.0, Thorne et al. 2018); Civil Comments and Jigsaw "
    "Unintended Bias (CC0); CLINC150 (CC BY 3.0, Larson et al. 2019); Banking77 (CC BY 4.0, Casanueva et al. 2020)")
DATA_NOTE = {
    "licence-clean": "This checkpoint does not use SST-2 or twitter-financial-news-sentiment. Both were in the general "
                     "training stage of an earlier internal research checkpoint; they were removed for licensing "
                     "reasons, and the checkpoint was retrained with the same recipe and seeds.",
    "research": "This is an earlier internal research checkpoint. Its general training stage also used SST-2 "
                "(no licence found for the dataset) and twitter-financial-news-sentiment (MIT on its dataset card; the "
                "text is tweets, whose platform terms restrict redistribution and training). Weigh this before using "
                "the weights commercially.",
}

CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3-Reranker-4B
library_name: transformers
pipeline_tag: text-classification
language:
- en
tags:
- retrieval
- multi-hop
- decision-model
- llavrag
---

# {name}

The 4B evidence judge of llavRAG ({variant_label}). Given a multi-hop question, the evidence found so far and a
candidate passage, it returns the probability that the passage states a fact that is **necessary** to answer the
question. llavRAG's standard tier runs it on every candidate of three retrieval rounds (BM25 + dense retrieval) that
follow the evidence found so far; no model generates text.

- **Use it through llavRAG local** (`llavrag download`, or `LLAVRAG_JUDGE_PATH=<this folder>`). The prompt format, the
  yes/no readout and the Platt calibration in `calib.json` are part of the model; a different prompt gives different
  probabilities.
- **Base model:** Qwen/Qwen3-Reranker-4B (Apache-2.0). **Modifications:** LoRA fine-tuning in stages (listwise
  retrieval, general decisions, on-policy retrieval states), merged into the weights; bf16.
- **Licence:** Apache-2.0 (`LICENSE`, `NOTICE`).

## Accuracy (for reference)

llavRAG standard tier with this checkpoint, development questions 0-349 of the multi-hop benchmark subsets
(one passage corpus per dataset). R@k: share of gold passages in the top k. AE@10: share of questions with every gold
passage in the top 10.

| dataset (questions) | R@5 | R@10 | AE@10 |
|---|---|---|---|
{rows}

Held-out and test results of the full system are in the paper{paper}.

## Training data

Labels are dataset gold only; no model-generated labels. Sources: {data}. {data_note} No question of the evaluation
subsets (questions 0-999 of MuSiQue, 2WikiMultihopQA and HotpotQA) or of MuSiQue-fresh is in any training file (exact
and 13-gram question matches: 0).

## Limitations

- Trained on English Wikipedia-style multi-hop questions. On other domains read `p` as a ranking signal and only
  roughly as a frequency.
- Fine-tuned on the training splits of MuSiQue, HotpotQA and 2WikiMultihopQA. Evaluation questions were excluded from
  training, but passages overlap (MuSiQue's splits share Wikipedia paragraphs); the paper reports the overlap.
- It judges necessity for *this* question. A passage whose fact is also available elsewhere can get a low probability.
- It is not a general-purpose reranker; we make no claim against rerankers.

## Files

`SHA256SUMS` lists every file. `PROVENANCE.json` gives the build lineage and hashes.
"""

NOTICE = """{name}
Copyright 2026 {holder}

Licensed under the Apache License, Version 2.0 (see LICENSE).

This model is a modified version of Qwen3-Reranker-4B, Copyright Alibaba Cloud (Qwen team), Apache License 2.0,
https://huggingface.co/Qwen/Qwen3-Reranker-4B. Modifications: LoRA fine-tuning (merged into the weights) as an evidence
judge for llavRAG, and a Platt calibration file (calib.json).

Training data and their licences: see README.md (model card). {data_note}
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def rows_from(numbers: dict | None) -> str:
    labels = {"MuSiQue": "MuSiQue dev (350)", "2Wiki": "2WikiMultihopQA dev (350)", "HotpotQA": "HotpotQA dev (350)"}
    out = []
    for k, lab in labels.items():
        r = (numbers or {}).get(k)
        if r:
            out.append(f"| {lab} | {r['R@5']:.1f} | {r['R@10']:.1f} | {r['AE@10']:.1f} |")
        else:
            out.append(f"| {lab} | pending | pending | pending |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", choices=("licence-clean", "research"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default=None)
    ap.add_argument("--card-numbers", type=Path, default=None)
    ap.add_argument("--paper-url", default="")
    ap.add_argument("--copyright", default="LLav Lab", help="copyright holder in NOTICE (as the repository NOTICE)")
    ap.add_argument("--no-tar", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    a = ap.parse_args()
    src = a.src.resolve()
    if not re.fullmatch(r"[A-Za-z0-9._\-]+", a.name):
        sys.exit("--name: letters, digits, '.', '_' and '-' only")
    missing = [f for f in REQUIRED if not (src / f).is_file()]
    weights = sorted(src.glob("*.safetensors"))
    if missing or not weights:
        sys.exit(f"{src}: missing {missing or 'model *.safetensors'}")
    calib = json.loads((src / "calib.json").read_text())
    if not (isinstance(calib.get("round0"), list) and isinstance(calib.get("rounds"), list)):
        sys.exit("calib.json needs 'round0' and 'rounds' Platt parameters")
    url = a.url or PLACEHOLDER_URL.format(name=a.name)
    numbers = json.loads(a.card_numbers.read_text()) if a.card_numbers else None
    rel = a.out.resolve() / a.name
    if rel.exists():
        sys.exit(f"{rel} exists; remove it or choose another --out")
    rel.mkdir(parents=True)

    # 1. weights and tokenizer files (hard links), never the local build MANIFEST.json or dotfiles
    shipped = []
    for p in sorted(src.iterdir()):
        if p.is_file() and not p.name.startswith(".") and p.name != "MANIFEST.json":
            link_or_copy(p, rel / p.name)
            shipped.append(p.name)
    # 2. licence, notice, model card, provenance
    shutil.copy2(REPO / "LICENSE", rel / "LICENSE")
    (rel / "NOTICE").write_text(NOTICE.format(name=a.name, holder=a.copyright, data_note=DATA_NOTE[a.variant]))
    label = "licence-clean release checkpoint" if a.variant == "licence-clean" else "research checkpoint of the paper"
    (rel / "README.md").write_text(CARD.format(name=a.name, variant_label=label, rows=rows_from(numbers),
                                               paper=f" ({a.paper_url})" if a.paper_url else "",
                                               data=DATA_COMMON, data_note=DATA_NOTE[a.variant]))
    prov = {"name": a.name, "variant": a.variant, "base_model": "Qwen/Qwen3-Reranker-4B",
            "packaged": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    if (src / "MANIFEST.json").is_file():
        m = json.loads((src / "MANIFEST.json").read_text())
        prov.update({k: m[k] for k in ("format", "lineage", "general_clean_sha256", "built") if k in m})
        prov["source_build_name"] = m.get("name")
    # 3. hashes: every file, the manifest for `llavrag download`, SHA256SUMS
    files = []
    for name in sorted(os.listdir(rel)):
        p = rel / name
        files.append({"path": name, "size": p.stat().st_size, "sha256": sha256(p)})
    if (src / "MANIFEST.json").is_file():
        old = {f["path"]: f["sha256"] for f in json.loads((src / "MANIFEST.json").read_text()).get("files", [])}
        bad = [f["path"] for f in files if f["path"] in old and old[f["path"]] != f["sha256"]]
        if bad:
            sys.exit(f"sha256 differs from the build manifest for {bad}")
        prov["build_manifest_hashes_match"] = sorted(f["path"] for f in files if f["path"] in old)
    prov["files"] = files
    (rel / "PROVENANCE.json").write_text(json.dumps(prov, indent=1) + "\n")
    files.append({"path": "PROVENANCE.json", "size": (rel / "PROVENANCE.json").stat().st_size,
                  "sha256": sha256(rel / "PROVENANCE.json")})
    files.sort(key=lambda f: f["path"])
    (rel / "SHA256SUMS").write_text("".join(f"{f['sha256']}  {f['path']}\n" for f in files))
    manifest = {"name": a.name, "kind": "judge", "url": url,
                "note": f"llavRAG 4B judge ({label}), bf16 HF safetensors + Platt calib.json; Apache-2.0",
                "files": files}
    (a.out.resolve() / f"{a.name}.judge.json").write_text(json.dumps(manifest, indent=1) + "\n")
    # 4. one tarball (uncompressed: bf16 weights do not compress) + its sha256
    summary = {"release_dir": str(rel), "manifest": f"{a.name}.judge.json", "url": url,
               "placeholder_url": url.startswith("https://REPLACE-ME"), "files": len(files),
               "bytes": sum(f["size"] for f in files)}
    if not a.no_tar:
        tpath = a.out.resolve() / f"{a.name}.tar"
        with tarfile.open(tpath, "w", format=tarfile.PAX_FORMAT) as t:
            for name in sorted(os.listdir(rel)):
                info = t.gettarinfo(rel / name, arcname=f"{a.name}/{name}")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                with (rel / name).open("rb") as f:
                    t.addfile(info, f)
        th = sha256(tpath)
        (a.out.resolve() / f"{a.name}.tar.sha256").write_text(f"{th}  {tpath.name}\n")
        summary.update({"tarball": tpath.name, "tarball_bytes": tpath.stat().st_size, "tarball_sha256": th})
        if not a.skip_verify:  # every member of the tarball against SHA256SUMS
            want = {f["path"]: f["sha256"] for f in files}
            with tarfile.open(tpath) as t:
                for mem in t:
                    h = hashlib.sha256()
                    fo = t.extractfile(mem)
                    for b in iter(lambda: fo.read(1 << 24), b""):
                        h.update(b)
                    nm = mem.name.split("/", 1)[1]
                    if nm in want and h.hexdigest() != want[nm]:
                        sys.exit(f"tarball member {mem.name}: sha256 mismatch")
            summary["tarball_verified"] = True
    # 5. no local paths in any text file we wrote
    leaks = [n for n in ("README.md", "NOTICE", "PROVENANCE.json", "SHA256SUMS")
             if re.search(r"/(?:Users|home)/|[A-Z]:\\\\", (rel / n).read_text())]
    if leaks:
        sys.exit(f"local paths in {leaks}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
