for dataset in qasper hotpot; do
    for split in train validation test; do
        for method in dense bm25 hybrid; do
            python run_e2equery.py --dataset "$dataset" --split "$split" --method "$method"
        done
    done
done


