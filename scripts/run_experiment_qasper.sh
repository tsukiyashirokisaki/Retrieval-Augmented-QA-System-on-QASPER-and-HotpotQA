#!/usr/bin/env bash
set -euo pipefail

dataset=qasper
splits=(train validation test)
methods=(dense bm25 hybrid)

for split in "${splits[@]}"; do
    for method in "${methods[@]}"; do
        python run_e2equery.py --dataset "$dataset" --split "$split" \
            --method "$method" --rerank
        python run_e2equery.py --dataset "$dataset" --split "$split" \
            --method "$method"
    done
done

