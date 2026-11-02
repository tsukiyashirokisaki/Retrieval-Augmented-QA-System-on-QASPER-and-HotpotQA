for dataset in hotpot; do
    for split in train validation; do
        for method in dense bm25 hybrid; do
            python run_e2equery.py --dataset "$dataset" --split "$split" --method "$method"
        done
    done
done


