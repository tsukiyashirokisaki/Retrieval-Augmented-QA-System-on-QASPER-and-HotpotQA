for dataset in qasper hotpot; do
    for split in train validation test; do
        python run_retrieval.py \
            --dataset "$dataset" \
            --split "$split" \
            --method all \
            --limit 20
    done
done