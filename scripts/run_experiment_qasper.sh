#!/usr/bin/env bash
# QASPER report workflow. Start Ollama and PostgreSQL/pgvector first; see README.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
RUN_DIR="${QASPER_RUN_DIR:-results/qasper_report_$(date +%Y%m%d_%H%M%S)}"
CACHE_DIR="${QASPER_CACHE_DIR:-artifacts/qasper_embeddings}"
PROCESSED_DIR="data_preprocessing/data/processed/qasper"
RAW_DIR="data_preprocessing/data/raw/qasper"
EMBEDDING_MODEL="embeddinggemma:300m"
MODEL="gemma4:e4b"
RERANKER_MODEL="cross-encoder/ms-marco-MiniLM-L6-v2"

if [[ -z "${VECTOR_DATABASE_URL:-}" ]]; then
    echo "Set VECTOR_DATABASE_URL to a running PostgreSQL/pgvector database; see the QASPER setup in README.md." >&2
    exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
    echo "Run directory already exists: $RUN_DIR. Set QASPER_RUN_DIR to a new directory." >&2
    exit 1
fi

# Fail before a long run if either service or model is unavailable.
"$PYTHON" -c 'import os, ollama, psycopg; ollama.show("embeddinggemma:300m"); ollama.show("gemma4:e4b"); conn = psycopg.connect(os.environ["VECTOR_DATABASE_URL"]); conn.execute("SELECT 1"); conn.close()'

validation_dir="$PROCESSED_DIR/validation"
if [[ ! -d "$validation_dir" && -d "$PROCESSED_DIR/dev" ]]; then
    validation_dir="$PROCESSED_DIR/dev"
fi
validation_raw="$RAW_DIR/qasper-validation-v0.3.json"
if [[ ! -f "$validation_raw" && -f "$RAW_DIR/qasper-dev-v0.3.json" ]]; then
    validation_raw="$RAW_DIR/qasper-dev-v0.3.json"
fi
if [[ ! -d "$PROCESSED_DIR" && ! -d "$RAW_DIR" ]]; then
    echo "Preparing QASPER data."
    "$PYTHON" data_preprocessing/prepare_qasper.py
fi
for split_dir in "$validation_dir" "$PROCESSED_DIR/test"; do
    for name in chunks questions evidence_chunk_map; do
        if [[ ! -f "$split_dir/${name}_qasper.jsonl" ]]; then
            echo "Missing $split_dir/${name}_qasper.jsonl. Prepare matching QASPER data first; see README.md." >&2
            exit 1
        fi
    done
done
for raw in "$validation_raw" "$RAW_DIR/qasper-test-v0.3.json"; do
    if [[ ! -f "$raw" ]]; then
        echo "Missing $raw. Prepare matching QASPER data first; see README.md." >&2
        exit 1
    fi
done

mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"
echo "QASPER results will be written to $RUN_DIR"

# Build or reuse a validated embedding cache and import it into pgvector.
for split in validation test; do
    "$PYTHON" run_retrieval.py --dataset qasper --split "$split" --method dense \
        --limit 1 --embedding-model "$EMBEDDING_MODEL" --dense-backend numpy \
        --embedding-cache-dir "$CACHE_DIR" --output-dir "$RUN_DIR/cache_setup/$split"
    "$PYTHON" -m retrieval.index_vectors --dataset qasper --split "$split" \
        --embedding-model "$EMBEDDING_MODEL" --cache-dir "$CACHE_DIR"
done

for method in all reranked; do
    "$PYTHON" run_retrieval.py --dataset qasper --split validation --method "$method" \
        --limit 100 --seed 42 --top-k 5 --candidate-k 20 \
        --embedding-model "$EMBEDDING_MODEL" --embedding-cache-dir "$CACHE_DIR" \
        --dense-backend pgvector --vector-search exact --reranker-device cpu \
        --reranker-model "$RERANKER_MODEL" --output-dir "$RUN_DIR/retrieval_$method"
done

for split in validation test; do
    for method in bm25 dense hybrid reranked; do
        "$PYTHON" run_qasper_full.py --split "$split" --method "$method" \
            --model "$MODEL" --embedding-model "$EMBEDDING_MODEL" \
            --embedding-cache-dir "$CACHE_DIR" --dense-backend pgvector \
            --vector-search exact --reranker-device cpu --reranker-model "$RERANKER_MODEL" \
            --top-k 5 --candidate-k 20 --max-tokens 512 --standardize-answers \
            --output-dir "$RUN_DIR/qa"
    done
    raw="$RAW_DIR/qasper-$split-v0.3.json"
    if [[ "$split" == validation ]]; then raw="$validation_raw"; fi
    "$PYTHON" -m scripts.qasper_rescore_evidence --split "$split" \
        --input-root "$RUN_DIR/qa/$split" --processed-dir data_preprocessing/data/processed \
        --raw "$raw" --output-dir "$RUN_DIR/${split}_paragraph_evidence"
done

"$PYTHON" query/evaluate_qasper_all.py \
    --retrieval-summary "$RUN_DIR/retrieval_all/qasper/validation/summary.json" \
    --reranked-summary "$RUN_DIR/retrieval_reranked/qasper/validation/summary.json" \
    --qa-root "$RUN_DIR/qa" \
    --validation-evidence "$RUN_DIR/validation_paragraph_evidence/summary.json" \
    --test-evidence "$RUN_DIR/test_paragraph_evidence/summary.json" \
    --output-dir "$RUN_DIR/csv"

echo "Finished. Report-format CSVs are in $RUN_DIR/csv/"
