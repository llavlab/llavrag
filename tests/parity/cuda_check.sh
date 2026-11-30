#!/bin/bash
# CUDA check of a built llavrag wheel on one NVIDIA GPU (written for a 12 GB RTX 3060 under WSL2 / Linux).
# Steps: fresh venv + wheel, unit tests (from the sdist), `llavrag info`, index + search on examples/docs, the MCP server
# answering one tool call, then MuSiQue dev q0-19 (index the corpus with the package's own CUDA embedder -> indexing
# speed; 20 questions -> per-question latency, R@10/AE@10, peak GPU memory). Writes $WORK/cuda-check.log and
# $WORK/summary.json. Nothing is uploaded; the only downloads are pip packages (and the embedder if EMBED_PATH is unset).
#
# env: WHEEL=llavrag-0.3.0-py3-none-any.whl  SDIST=llavrag-0.3.0.tar.gz  WORK=~/llavrag030-cuda
#      JUDGE_PATH=<fused judge dir>   (or GENERAL_MERGED=<llav-0.5-general-lic dir> + ROUNDS=<licr adapter dir> to build it)
#      EMBED_PATH=<Qwen3-Embedding-4B dir> (optional)  DATA_DIR=<dir with musique.json + musique_corpus.json>
#      GPU=0  PY=python3.12
set -u
WORK=${WORK:-$HOME/llavrag030-cuda}; GPU=${GPU:-0}; PY=${PY:-python3.12}
mkdir -p $WORK; cd $WORK; L=$WORK/cuda-check.log; : > $L
export CUDA_VISIBLE_DEVICES=$GPU LLAVRAG_HOME=$WORK/home TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
log(){ echo "$(date +%F_%T) $*" | tee -a $L; }
step(){ local name=$1; shift; local t=$(date +%s.%N); "$@" >> $L 2>&1; local rc=$?; log "STEP $name rc=$rc $(python3 -c "print(round($(date +%s.%N)-$t,1))")s"; return $rc; }
log "host $(hostname); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i $GPU); RAM $(free -g | awk '/Mem/{print $2" GB, available "$7" GB"}')"
step venv uv venv $WORK/venv --python $PY -q || exit 1
VP=$WORK/venv/bin/python; LB=$WORK/venv/bin/llavrag
step install env VIRTUAL_ENV=$WORK/venv uv pip install -q "$WHEEL" pytest || exit 1
$VP -c "import torch, transformers, llavrag; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), 'transformers', transformers.__version__, 'llavrag', llavrag.__version__)" | tee -a $L
mkdir -p src && tar -xzf "$SDIST" -C src && SRC=$(ls -d $WORK/src/llavrag-*)
step pytest bash -c "cd $SRC && $VP -m pytest -q tests/ -p no:cacheprovider"
if [ -z "${JUDGE_PATH:-}" ]; then
  VIRTUAL_ENV=$WORK/venv uv pip install -q safetensors >> $L 2>&1
  step build-judge $VP $SRC/scripts/build_judge_weights.py --general-merged "$GENERAL_MERGED" --rounds "$ROUNDS" --out $WORK/judge-built || exit 1
  # sha256 check against the package manifest (same file list): copies into $LLAVRAG_HOME/models if it matches
  if $LB download judge --from $WORK/judge-built >> $L 2>&1; then log "judge build: sha256 IDENTICAL to the manifest"; JUDGE_PATH=$LLAVRAG_HOME/models/llavrag-judge-4b-lic-r1200
  else log "judge build: sha256 differs from the manifest (CPU rounding?); using the build directly"; JUDGE_PATH=$WORK/judge-built; fi
fi
export LLAVRAG_JUDGE_PATH=$JUDGE_PATH
[ -n "${EMBED_PATH:-}" ] && export LLAVRAG_EMBED_PATH=$EMBED_PATH || step download-embedder $LB download embedder
step info $LB info
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU -lms 500 > $WORK/gpu-mem.csv 2>/dev/null &  # nvidia-smi ignores CUDA_VISIBLE_DEVICES
SMI=$!
step index-examples $LB index $SRC/examples/docs --index examples
step search-examples bash -c "$LB search --index examples -k 5 --json 'Who approves international travel for the team that runs Project Kestrel?' 'Which office handles the battery supplier of the floor-cleaning platform?' > $WORK/examples-search.jsonl"
$VP -c "
import json
for l in open('$WORK/examples-search.jsonl'):
    r = json.loads(l); print('Q:', r['question'], '| wall', r['wall_s'], 's | judged', r['judged_passages']); [print('  ', x['rank'], round(x['p'], 3), x['title'], '|', x['source'].split('/')[-1]) for x in r['results']]
" | tee -a $L
step mcp $VP $SRC/tests/mcp_client_check.py $LB examples "Who is the director responsible for the team running the Rotterdam pilot?"
if [ -n "${DATA_DIR:-}" ]; then
  $VP -c "
import json
c = json.load(open('$DATA_DIR/musique_corpus.json'))
with open('$WORK/musique.jsonl', 'w') as f:
    for i, x in enumerate(c): f.write(json.dumps({'title': x['title'], 'text': x['text'], 'source': f'musique#{i}'}, ensure_ascii=False) + '\n')
print(len(c), 'passages')" | tee -a $L
  step index-musique $LB index $WORK/musique.jsonl --index $WORK/idx-musique
  grep -E "passages/s|indexed" $L | tail -2
  step run-musique-20 $VP $SRC/tests/parity/run_package.py --index $WORK/idx-musique --data-dir $DATA_DIR --dataset musique --start 0 --limit 20 --out $WORK/musique-q0-19.jsonl
  $VP -m llavrag.core.score $WORK/musique-q0-19.jsonl --dataset musique --data-dir $DATA_DIR | tee -a $L
fi
kill $SMI 2>/dev/null
$VP - <<PY | tee -a $L
import json, statistics as st
out = {}
try:
    rows = [json.loads(l) for l in open("$WORK/musique-q0-19.jsonl")]
    w = [r["wall_s"] for r in rows]
    out["musique_q0_19"] = {"n": len(rows), "median_s": round(st.median(w), 2), "mean_s": round(st.mean(w), 2),
                            "max_s": max(w), "judged_mean": round(st.mean(r["judged_passages"] for r in rows), 1),
                            "placement": rows[0]["placement"], "load_s": rows[0]["load_s"]}
except FileNotFoundError:
    pass
try:
    mem = [int(x) for x in open("$WORK/gpu-mem.csv").read().split() if x.strip().isdigit()]
    out["gpu_mem_peak_mib"] = max(mem) if mem else None
except FileNotFoundError:
    pass
json.dump(out, open("$WORK/summary.json", "w"), indent=1); print("SUMMARY", json.dumps(out))
PY
log "CUDA CHECK DONE"
