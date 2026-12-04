#!/usr/bin/env bash
set -euo pipefail

dataset=hotpot
split=validation
limit=0.35
methods=(dense bm25 hybrid)

for method in "${methods[@]}"; do
    python run_e2equery.py --dataset "$dataset" --split "$split" \
        --method "$method" --limit "$limit" --rerank
    python run_e2equery.py --dataset "$dataset" --split "$split" \
        --method "$method" --limit "$limit"
done
