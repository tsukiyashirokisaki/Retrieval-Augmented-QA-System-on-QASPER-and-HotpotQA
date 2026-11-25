#!/bin/bash
# Retrieval-quality comparison only; reuses the completed corpus cache.
# Submit from project root: mkdir -p logs; sbatch scripts/run_retrieval_experiment.sbatch
#SBATCH --job-name=cs6400-retrieval
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export HOSTNAME=$(hostname)
OLLAMA_BIN="${OLLAMA_EXECUTABLE:-$HOME/scratch/ollama-local/bin/ollama}"
[ -x "$OLLAMA_BIN" ] || { echo "Ollama binary not found: $OLLAMA_BIN"; exit 1; }
module load llm-python-apis
source .venv-pace/bin/activate
export PATH="$(dirname "$OLLAMA_BIN"):$PATH"
export PYTHONUNBUFFERED=1
export OLLAMA_MODELS="$HOME/scratch/.ollama/models"
export OLLAMA_HOST="127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))"
export OLLAMA_NUM_PARALLEL=1
mkdir -p logs
"$OLLAMA_BIN" serve > "logs/ollama-retrieval-$SLURM_JOB_ID.log" 2>&1 &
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
DATASET=${DATASET:-qasper}
SPLIT=${SPLIT:-validation}
LIMIT=${LIMIT:-100}
python run_retrieval.py --dataset "$DATASET" --split "$SPLIT" \
    --method "${METHOD:-all}" --limit "$LIMIT" --seed 42 --top-k 5 --candidate-k "${CANDIDATE_K:-20}" \
    --reranker-model "${RERANKER_MODEL:-cross-encoder/ms-marco-MiniLM-L6-v2}" \
    --reranker-device "${RERANKER_DEVICE:-cuda}" \
    --reranker-batch-size "${RERANKER_BATCH_SIZE:-16}" \
    --embedding-model "${EMBEDDING_MODEL:-embeddinggemma:300m}" \
    --embedding-cache-dir "${CACHE_DIR:-$HOME/scratch/cs6400-embedding-cache}" \
    --require-cache \
    --output-dir "results/retrieval_${DATASET}_${SPLIT}_${LIMIT}_$SLURM_JOB_ID"
