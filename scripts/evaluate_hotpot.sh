#!/usr/bin/env bash
set -euo pipefail

methods=(bm25 dense hybrid)
splits=(validation)
hops_values=(${HOPS_VALUES:-1 2})
output_csv="${OUTPUT_CSV:-predictions/hotpot/evaluation.csv}"
mkdir -p "$(dirname "$output_csv")"
printf 'split,method,rerank,hops,samples,e2e_latency_mean_seconds,e2e_latency_std_seconds,em,f1,prec,recall,sp_em,sp_f1,sp_prec,sp_recall,joint_em,joint_f1,joint_prec,joint_recall\n' > "$output_csv"

for split in "${splits[@]}"; do
    for method in "${methods[@]}"; do
        for hops in "${hops_values[@]}"; do
            for rerank in false true; do
                rerank_suffix=""
                if [[ "$rerank" == true ]]; then
                    rerank_suffix=_rerank
                fi
                prediction_file="predictions/hotpot/${split}_${method}${rerank_suffix}_hops${hops}.jsonl"
                latency_file="${prediction_file}.latency.jsonl"
                echo "Evaluating ${split}/${method} (rerank=${rerank}, hops=${hops})"
                python query/evaluate_hotpot.py \
                    --gold_file "data/hotpot/${split}.json" \
                    --prediction_file "$prediction_file" \
                    --eval_subset \
                    --output_csv "$output_csv" \
                    --split "$split" \
                    --method "$method" \
                    --rerank "$rerank" \
                    --hops "$hops" \
                    --latency_file "$latency_file"
            done
        done
    done
done
