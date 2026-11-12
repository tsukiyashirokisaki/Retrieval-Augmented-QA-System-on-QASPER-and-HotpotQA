#!/bin/bash
# Submit from project root: mkdir -p logs; sbatch scripts/build_embeddings.sbatch
# Array tasks: 0 qasper/train, 1 qasper/validation, 2 qasper/test,
#              3 hotpot/train, 4 hotpot/validation, 5 hotpot/test.
# One task at a time limits reserved GPU time. Each task builds a full corpus.
#SBATCH --job-name=cs6400-embeddings
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%1
#SBATCH --output=logs/%x-%A_%a.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export HOSTNAME=$(hostname)
OLLAMA_BIN="${OLLAMA_EXECUTABLE:-$HOME/scratch/ollama-local/bin/ollama}"
if [ ! -x "$OLLAMA_BIN" ]; then
    echo "Set OLLAMA_EXECUTABLE to your installed Ollama binary."
    exit 1
fi
module load llm-python-apis
export PATH="$(dirname "$OLLAMA_BIN"):$PATH"
if [ ! -x .venv-pace/bin/python ]; then
    python3 -m venv --system-site-packages .venv-pace
fi
source .venv-pace/bin/activate
python -m pip install -r requirements.txt

DATASETS=(qasper qasper qasper hotpot hotpot hotpot)
SPLITS=(train validation test train validation test)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}
CACHE_DIR=${CACHE_DIR:-$HOME/scratch/cs6400-embedding-cache}
export PYTHONUNBUFFERED=1
export OLLAMA_MODELS="$HOME/scratch/.ollama/models"
export OLLAMA_HOST="127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))"
export OLLAMA_NUM_PARALLEL=1
mkdir -p logs "$OLLAMA_MODELS" "$CACHE_DIR"
"$OLLAMA_BIN" serve > "logs/ollama-embeddings-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 60); do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "Ollama exited; inspect server log."; exit 1; }
    if curl --max-time 2 -fsS "http://$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done
[ "$ready" = 1 ] || { echo "Ollama startup timed out"; exit 1; }
"$OLLAMA_BIN" pull "${EMBEDDING_MODEL:-embeddinggemma:300m}"
echo "Embedding $DATASET/$SPLIT on $(hostname)"
python -m retrieval.build_embeddings --dataset "$DATASET" --split "$SPLIT" \
    --cache-dir "$CACHE_DIR" --embedding-model "${EMBEDDING_MODEL:-embeddinggemma:300m}" \
    --batch-size "${BATCH_SIZE:-16}"
