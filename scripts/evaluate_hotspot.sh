#!/usr/bin/env bash
set -euo pipefail

methods=(bm25 dense hybrid)
splits=(validation)
hops=${HOPS:-1}
for split in "${splits[@]}"; do
    for method in "${methods[@]}"; do
        for rerank in false true; do
            rerank_suffix=""
            if [[ "$rerank" == true ]]; then
                rerank_suffix=_rerank
            fi
            prediction_file="predictions/hotpot/${split}_${method}${rerank_suffix}_hops${hops}.jsonl"
            echo "Evaluating ${split}/${method} (rerank=${rerank}, hops=${hops})"
            python query/evaluate_hotpot.py \
                --gold_file "data/hotpot/${split}.json" \
                --prediction_file "$prediction_file" \
                --eval_subset
        done
    done
done
