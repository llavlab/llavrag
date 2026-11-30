#!/bin/bash
# Clean install from a built wheel, as a user would run it: fresh venv, `llavrag info`, index examples/docs, two
# searches, the MCP server answering tool calls. Models come from LLAVRAG_JUDGE_PATH / LLAVRAG_EMBED_PATH if set,
# otherwise `llavrag download` fetches them. usage: tests/clean_install.sh WHEEL WORK_DIR [PYTHON]
set -u
WHEEL=$1; WORK=$2; PY=${3:-python3.11}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$WORK"; L=$WORK/clean-install.log; : > "$L"
export LLAVRAG_HOME=$WORK/home TOKENIZERS_PARALLELISM=false
t(){ local name=$1; shift; local s=$(date +%s); "$@" >> "$L" 2>&1; local rc=$?; echo "STEP $name rc=$rc $(( $(date +%s) - s ))s" | tee -a "$L"; return $rc; }
t venv uv venv "$WORK/venv" --python "$PY" -q || exit 1
t install env VIRTUAL_ENV="$WORK/venv" uv pip install -q "$WHEEL" || exit 1
LB=$WORK/venv/bin/llavrag
"$LB" --version | tee -a "$L"
t info "$LB" info
t index /usr/bin/time -p "$LB" index "$ROOT/examples/docs" --index quickstart
t search /usr/bin/time -p "$LB" search --index quickstart -k 5 \
  "Who approves international travel for the team that runs Project Kestrel?" \
  "Which office handles the battery supplier of the floor-cleaning platform?"
t search-json bash -c "'$LB' search --index quickstart -k 3 --json --log-states 'Who approves international travel for the team that runs Project Kestrel?' > '$WORK/search.json'"
VIRTUAL_ENV="$WORK/venv" uv pip install -q mcp >> "$L" 2>&1
t mcp "$WORK/venv/bin/python" -W ignore "$ROOT/tests/mcp_client_check.py" "$LB" quickstart \
  "Who is the director responsible for the team running the Rotterdam pilot?"
echo "clean install done $(date +%T)" | tee -a "$L"
