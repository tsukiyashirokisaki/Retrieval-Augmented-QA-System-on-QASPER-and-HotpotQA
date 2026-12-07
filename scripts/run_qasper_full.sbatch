#!/bin/bash
# Nine full-split QA jobs, one at a time. Identical resubmissions resume predictions.
#SBATCH --job-name=cs6400-qasper-f1
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-8%1
#SBATCH --output=logs/%x-%A_%a.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export HOSTNAME=$(hostname)
module load llm-python-apis
source .venv-pace/bin/activate
# Prefer the pinned installation used by the team's Gemma 4 serving script.
OLLAMA_BIN="${OLLAMA_EXECUTABLE:-$HOME/scratch/ollama-v0.40.0/bin/ollama}"
if [ ! -x "$OLLAMA_BIN" ]; then
    OLLAMA_BIN="$HOME/scratch/ollama-local/bin/ollama"
fi
[ -x "$OLLAMA_BIN" ] || { echo "Install a Gemma 4-compatible Ollama or set OLLAMA_EXECUTABLE"; exit 1; }
export PATH="$(dirname "$OLLAMA_BIN"):$PATH"
export PYTHONUNBUFFERED=1
export OLLAMA_MODELS="$HOME/scratch/.ollama/models"
export OLLAMA_HOST="127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))"
export OLLAMA_CONTEXT_LENGTH=16384
export OLLAMA_NUM_PARALLEL=1
mkdir -p logs
"$OLLAMA_BIN" serve > "logs/ollama-qasper-f1-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 60); do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "Ollama exited"; exit 1; }
    if curl --max-time 2 -fsS "http://$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done
[ "$ready" = 1 ] || { echo "Ollama startup timed out"; exit 1; }
SPLITS=(train train train validation validation validation test test test)
METHODS=(bm25 dense hybrid bm25 dense hybrid bm25 dense hybrid)
MODEL=${MODEL:-gemma4:e4b}
EXTRA_ARGS=()
DEFAULT_OUTPUT=results/qasper_full_gemma4_full_chunks
if [ "${STANDARDIZE_ANSWERS:-0}" = 1 ]; then
    EXTRA_ARGS+=(--standardize-answers)
    DEFAULT_OUTPUT=results/qasper_full_gemma4_standardized_full_chunks
fi
"$OLLAMA_BIN" pull "$MODEL"
"$OLLAMA_BIN" pull embeddinggemma:300m
python run_qasper_full.py --split "${SPLITS[$SLURM_ARRAY_TASK_ID]}" \
    --method "${METHODS[$SLURM_ARRAY_TASK_ID]}" --model "$MODEL" \
    --embedding-cache-dir "${CACHE_DIR:-$HOME/scratch/cs6400-embedding-cache}" \
    --output-dir "${OUTPUT_DIR:-$DEFAULT_OUTPUT}" \
    --max-tokens 512 "${EXTRA_ARGS[@]}"
