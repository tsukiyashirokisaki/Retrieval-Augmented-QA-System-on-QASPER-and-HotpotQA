#!/usr/bin/env bash
set -euo pipefail

dataset=hotpot
split=${SPLIT:-validation}
limit=${LIMIT:-100}
top_k=${TOP_K:-10}
candidate_k=${CANDIDATE_K:-5000}
hops_values=(${HOPS_VALUES:-1 2})
methods=(${METHODS:-bm25 dense hybrid})
rerank_modes=(plain rerank)

for hops in "${hops_values[@]}"; do
    for method in "${methods[@]}"; do
        for rerank_mode in "${rerank_modes[@]}"; do
            args=(
                --dataset "$dataset"
                --split "$split"
                --method "$method"
                --limit "$limit"
                --hops "$hops"
                --candidate-k "$candidate_k"
                --top-k "$top_k"
            )
            if [[ "$rerank_mode" == rerank ]]; then
                args+=(--rerank)
            fi

            echo "Running HotpotQA: method=$method hops=$hops rerank=$rerank_mode limit=$limit"
            python run_e2equery.py "${args[@]}"
        done
    done
done
