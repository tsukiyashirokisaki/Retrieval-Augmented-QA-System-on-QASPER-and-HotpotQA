#!/usr/bin/env bash
set -euo pipefail

dataset=hotpot
split=validation
limit=100
hops=1
methods=(dense bm25 hybrid)

for method in "${methods[@]}"; do
    python run_e2equery.py --dataset "$dataset" --split "$split" \
        --method "$method" --limit "$limit" --rerank --hops "$hops"
    python run_e2equery.py --dataset "$dataset" --split "$split" \
        --method "$method" --limit "$limit" --hops "$hops"
done
