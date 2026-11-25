from pathlib import Path
from datasets import load_dataset
import json
from data_preprocessing.load_processed_data import PROCESSED_DIR, load_processed_split
from query.llm_utils import chat, get_qasper_prediction, get_hotpot_prediction
from query.pipeline import get_qasper_prompts
from query.prompts import get_hotpot_prompt
from retrieval.pipeline import RetrievalPipeline
from retrieval.reranker import add_reranker_arguments, reranker_options
from run_retrieval import prepare_inputs
from tqdm import tqdm
import os
import argparse

def query_qasper(args, pipeline, out_path="data/qasper/predictions.jsonl"):
    dataset = load_dataset("allenai/qasper", split=args.split)
    with open(out_path, "w") as f:
        for data in tqdm(dataset):
            prompts, full_evidences = get_qasper_prompts(args, data, pipeline, args.evidence_max_len)
            for i, (prompt, full_evidence) in enumerate(zip(prompts, full_evidences)):
                question_id = data["qas"]["question_id"][i] # type: ignore
                response = chat(prompt, model=args.model)
                prediction = get_qasper_prediction(question_id, response, full_evidence)
                f.write(json.dumps(prediction) + "\n")

def query_hotpot(args, pipeline, out_path="data/hotpot/predictions.json"):
    predictions = {
        "answer": {},
        "sp": {}
    }
    dataset = load_dataset("hotpotqa/hotpot_qa","fullwiki", split=args.split)
    for data in dataset:
        prompt = get_hotpot_prompt(data)
        response = chat(prompt, model=args.model)
        prediction = get_hotpot_prediction(data["id"], response) # type: ignore
        predictions["answer"][data["id"]] = prediction["answer"] # type: ignore
        predictions["sp"][data["id"]] = prediction["sp"]     # type: ignore
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

def parse_args():
    parser = argparse.ArgumentParser(description="Run dataset retrieval pipeline.")

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["qasper", "hotpot"],
        help="Dataset to evaluate."
    )
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["train", "validation", "test"],
        help="Dataset split."
    )
    parser.add_argument("--embedding-model", type=str, default="embeddinggemma:300m")
    parser.add_argument("--model", type=str, default="gemma4:e4b")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--method", type=str, default="bm25",
                        choices=["dense", "bm25", "hybrid", "reranked"])
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--evidence-max-len", type=int, default=250)
    parser.add_argument("--standardize-answers", action="store_true",
                        help="Use exact Unanswerable/Yes/No output wording for QASPER")

    add_reranker_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.dataset == "hotpot" and args.method == "reranked":
        raise SystemExit("HotpotQA QA currently uses supplied context; use run_retrieval.py to evaluate reranking on HotpotQA.")

    processed_dir = PROCESSED_DIR

    output_dir = Path("artifacts/dataset_retrieval")
    data = load_processed_split(args.split, args.dataset, processed_dir)
    chunks, _ = prepare_inputs(data)

    pipeline = RetrievalPipeline(
        chunks,
        embedding_model=args.embedding_model,
        cache_dir=str(output_dir / "embeddings"),
        cache_namespace=f"{args.dataset}/{args.split}",
        **reranker_options(args)
    )

    os.makedirs(f"predictions/{args.dataset}", exist_ok=True)

    query_fn = query_qasper if args.dataset == "qasper" else query_hotpot
    query_fn(
        args,
        pipeline,
        f"predictions/{args.dataset}/{args.split}_{args.method}.jsonl"
    )


if __name__ == "__main__":
    main()
