for split in train validation test; do
    python query/evaluate_qasper.py \
        --gold "data/qasper/${split}.json" \
        --predictions "predictions/qasper/${split}.jsonl"
done