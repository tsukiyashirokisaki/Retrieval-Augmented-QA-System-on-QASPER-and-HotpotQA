methods="bm25 dense hybrid"
for split in validation; do
    for method in $methods; do
        echo $method
        python query/evaluate_hotpot.py \
            --gold_file data/hotpot/${split}.json \
            --prediction_file predictions/hotpot/${split}_${method}.jsonl
    done
done