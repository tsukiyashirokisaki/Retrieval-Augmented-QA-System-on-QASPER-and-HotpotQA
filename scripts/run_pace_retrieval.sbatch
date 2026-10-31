#!/bin/bash
# Adapted from the course NL2SQL scripts/run_pace.sbatch.
# Submit from the project root on PACE ICE:
#   mkdir -p logs
#   sbatch scripts/run_pace_retrieval.sbatch
#   sbatch --export=ALL,LIMIT=500 scripts/run_pace_retrieval.sbatch
# Optional overrides: METHOD, SPLIT, BATCH_SIZE, EMBEDDING_MODEL, LLM_MODEL,
# CACHE_DIR, OUTPUT_DIR, MAX_TOKENS, END_TO_END (0 for retrieval only),
# OLLAMA_EXECUTABLE (absolute path to a newer user-installed Ollama binary).
#SBATCH --job-name=cs6400-rag
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "Node $(hostname) | $(date) | job $SLURM_JOB_ID"

# Preserve the course module ordering workaround.
export HOSTNAME=$(hostname)
if [ -n "${OLLAMA_EXECUTABLE:-}" ]; then
    OLLAMA_BIN="$OLLAMA_EXECUTABLE"
    if [ ! -x "$OLLAMA_BIN" ]; then
        echo "OLLAMA_EXECUTABLE is not executable: $OLLAMA_BIN"
        exit 1
    fi
else
    module load ollama/0.12.11
    OLLAMA_BIN=$(command -v ollama)
fi
module load llm-python-apis
export PATH="$(dirname "$OLLAMA_BIN"):$PATH"

# Reuse the module's packages while keeping project installs in a separate env.
if [ ! -x .venv-pace/bin/python ]; then
    python3 -m venv --system-site-packages .venv-pace
fi
source .venv-pace/bin/activate
python --version
python -m pip install -r requirements.txt

export PYTHONUNBUFFERED=1
export OLLAMA_MODELS="$HOME/scratch/.ollama/models"
export OLLAMA_HOST="127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))"
export OLLAMA_CONTEXT_LENGTH=16384
# The current experiment loop is sequential; it doesn't need four parallel slots.
export OLLAMA_NUM_PARALLEL=1
mkdir -p "$OLLAMA_MODELS" logs

EMBEDDING_MODEL=${EMBEDDING_MODEL:-embeddinggemma:300m}
LLM_MODEL=${LLM_MODEL:-gemma3:4b}
LIMIT=${LIMIT:-5}
METHOD=${METHOD:-all}
SPLIT=${SPLIT:-dev}
BATCH_SIZE=${BATCH_SIZE:-16}
CACHE_DIR=${CACHE_DIR:-$HOME/scratch/cs6400-embedding-cache}
OUTPUT_DIR=${OUTPUT_DIR:-artifacts/pace_gemma_$LIMIT}

nvidia-smi
"$OLLAMA_BIN" serve > "logs/ollama-$SLURM_JOB_ID.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
ready=0
for i in $(seq 1 60); do
    if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
        echo "Ollama exited. Check logs/ollama-$SLURM_JOB_ID.log"
        exit 1
    fi
    if curl --max-time 2 -fsS "http://$OLLAMA_HOST/api/tags" >/dev/null; then
        ready=1
        break
    fi
    sleep 1
done
if [ "$ready" -ne 1 ]; then
    echo "Ollama startup timed out. Check its server log."
    exit 1
fi

if [ "$METHOD" != bm25 ]; then
    "$OLLAMA_BIN" pull "$EMBEDDING_MODEL"
fi
EXTRA_ARGS=()
if [ "${END_TO_END:-1}" = 1 ]; then
    "$OLLAMA_BIN" pull "$LLM_MODEL"
    EXTRA_ARGS+=(--end-to-end --llm-model "$LLM_MODEL")
fi

echo "Method=$METHOD | split=$SPLIT | questions=$LIMIT | embedding=$EMBEDDING_MODEL | answer=$LLM_MODEL"
echo "Embedding checkpoints/cache: $CACHE_DIR"
python run_retrieval.py \
    --dataset qasper --split "$SPLIT" --method "$METHOD" \
    --limit "$LIMIT" --seed 42 \
    --embedding-model "$EMBEDDING_MODEL" \
    --embedding-batch-size "$BATCH_SIZE" \
    --embedding-cache-dir "$CACHE_DIR" \
    --max-tokens "${MAX_TOKENS:-1024}" \
    --output-dir "$OUTPUT_DIR" \
    "${EXTRA_ARGS[@]}"

echo "Finished: $OUTPUT_DIR/qasper/$SPLIT/summary.json"
echo "Context truncation log entries: $(grep -c 'truncating input prompt' "logs/ollama-$SLURM_JOB_ID.log" || true)"
