#!/usr/bin/env bash
set -euo pipefail

datasets=(qasper hotpot)
splits=(train validation test)

for dataset in "${datasets[@]}"; do
    for split in "${splits[@]}"; do
        python run_retrieval.py \
            --dataset "$dataset" \
            --split "$split" \
            --method all \
            --limit 20
    done
done
