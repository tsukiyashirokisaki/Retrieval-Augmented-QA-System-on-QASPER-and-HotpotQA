#!/bin/bash
# One task per invocation: STAGE=retrieval, reranked, or qa.
# For qa also set METHOD=bm25|dense|hybrid|reranked.
# Each job starts its own private PostgreSQL server and imports the existing cache.
# Submit with: sbatch --export=ALL,STAGE=retrieval scripts/qasper_pace.sbatch
# Use the same RUN_DIR, CACHE_DIR and model settings for every stage.
#SBATCH --job-name=qasper-study
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HOSTNAME="$(hostname)"
module load llm-python-apis
source .venv-pace/bin/activate
export PYTHONUNBUFFERED=1
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/scratch/.ollama/models}"
export OLLAMA_HOST="127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))"
export OLLAMA_CONTEXT_LENGTH=16384
export OLLAMA_NUM_PARALLEL=1
OLLAMA_BIN="${OLLAMA_EXECUTABLE:-$HOME/scratch/ollama-local/bin/ollama}"
RUN_DIR="${RUN_DIR:-results/qasper_validation_pgvector_reranker}"
CACHE_DIR="${CACHE_DIR:-$HOME/scratch/cs6400-embedding-cache}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-embeddinggemma:300m}"
MODEL="${MODEL:-gemma4:e4b}"
RERANKER_MODEL="${RERANKER_MODEL:-cross-encoder/ms-marco-MiniLM-L6-v2}"
STAGE="${STAGE:?Set STAGE to retrieval, reranked, or qa}"
case "$STAGE" in retrieval|reranked|qa) ;; *) echo "Unknown STAGE: $STAGE"; exit 1 ;; esac
if [[ "$STAGE" == qa ]]; then
    METHOD="${METHOD:?Set METHOD to bm25, dense, hybrid, or reranked}"
    case "$METHOD" in bm25|dense|hybrid|reranked) ;; *) echo "Unknown METHOD: $METHOD"; exit 1 ;; esac
fi
mkdir -p "$RUN_DIR" logs

PG_BIN="${PG_BIN:-$HOME/scratch/qasper-pg/bin}"
[ -x "$PG_BIN/initdb" ] && [ -x "$PG_BIN/pg_ctl" ] || { echo "PostgreSQL not found in $PG_BIN"; exit 1; }
PG_JOB_DIR="$(mktemp -d /tmp/qasper-study.XXXXXXXX)"
SERVER_PID=""
cleanup() {
    if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; fi
    if [ -f "$PG_JOB_DIR/data/postmaster.pid" ]; then
        if ! "$PG_BIN/pg_ctl" -D "$PG_JOB_DIR/data" -m fast -w stop; then
            echo "Could not stop PostgreSQL; leaving its data in $PG_JOB_DIR" >&2
            return
        fi
    fi
    # This exact directory was created privately by mktemp above.
    case "$PG_JOB_DIR" in /tmp/qasper-study.*) rm -rf -- "$PG_JOB_DIR" ;; esac
}
trap cleanup EXIT
trap 'exit 143' TERM
"$PG_BIN/initdb" -D "$PG_JOB_DIR/data" --auth-local=peer --auth-host=reject --no-locale --encoding=UTF8
"$PG_BIN/pg_ctl" -D "$PG_JOB_DIR/data" -l "$RUN_DIR/postgres-$SLURM_JOB_ID.log" \
    -o "-k $PG_JOB_DIR -p 55432 -c listen_addresses=''" -w start
export VECTOR_DATABASE_URL="host=$PG_JOB_DIR port=55432 dbname=postgres"
echo "Importing validation embeddings into this job's temporary PostgreSQL database"
python -m retrieval.index_vectors --dataset qasper --split validation \
    --embedding-model "$EMBEDDING_MODEL" --cache-dir "$CACHE_DIR"

[ -x "$OLLAMA_BIN" ] || { echo "Ollama binary not found: $OLLAMA_BIN"; exit 1; }
"$OLLAMA_BIN" serve > "logs/ollama-qasper-study-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
ready=0
for attempt in $(seq 1 60); do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "Ollama exited"; exit 1; }
    if curl --max-time 2 -fsS "http://$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then ready=1; break; fi
    sleep 1
done
[ "$ready" = 1 ] || { echo "Ollama startup timed out"; exit 1; }
"$OLLAMA_BIN" show "$EMBEDDING_MODEL" >/dev/null

common=(--dataset qasper --split validation --limit 100 --seed 42 --top-k 5 --candidate-k 20
        --embedding-model "$EMBEDDING_MODEL" --embedding-cache-dir "$CACHE_DIR"
        --dense-backend pgvector --vector-search exact --reranker-model "$RERANKER_MODEL")
case "$STAGE" in
    retrieval|reranked)
        if [[ "$STAGE" == retrieval ]]; then method=all; else method=reranked; fi
        output="$RUN_DIR/retrieval_$STAGE"
        [ ! -e "$output/qasper/validation/summary.json" ] || { echo "Results exist; choose a new RUN_DIR"; exit 1; }
        python run_retrieval.py "${common[@]}" --method "$method" --output-dir "$output"
        ;;
    qa)
        "$OLLAMA_BIN" show "$MODEL" >/dev/null
        python run_qasper_full.py --split validation --method "$METHOD" --model "$MODEL" \
            --embedding-model "$EMBEDDING_MODEL" --embedding-cache-dir "$CACHE_DIR" \
            --dense-backend pgvector --vector-search exact --reranker-model "$RERANKER_MODEL" \
            --top-k 5 --candidate-k 20 --max-tokens 512 \
            --output-dir "$RUN_DIR/qa"
        ;;
    *) echo "Unknown STAGE: $STAGE"; exit 1 ;;
esac
