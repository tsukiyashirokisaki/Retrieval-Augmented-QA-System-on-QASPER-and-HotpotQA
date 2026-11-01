for split in train validation test; do
    for method in dense bm25 hybrid; do
        echo "${split}_${method}"
        python query/evaluate_qasper.py \
            --gold "data/qasper/${split}.json" \
            --predictions "predictions/qasper/${split}_${method}.jsonl"
    done
done