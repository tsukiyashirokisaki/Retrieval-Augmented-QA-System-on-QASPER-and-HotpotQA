from pathlib import Path
from datasets import load_dataset
import json
from data_preprocessing.load_processed_data import PROCESSED_DIR, load_processed_split
from query.llm_utils import chat, get_qasper_prediction, get_hotpot_prediction
from query.pipeline import get_qasper_prompts
from query.prompts import get_hotpot_prompt
from retrieval.pipeline import RetrievalPipeline
from retrieval.vector_db import add_vector_arguments, vector_options
from run_retrieval import prepare_inputs
from tqdm import tqdm
import os
import argparse
import random
from time import perf_counter

def load_limited_dataset(path, split, limit, *config, allowed_ids=None):
    """Load a split, optionally restrict it to IDs represented by the corpus."""
    dataset = load_dataset(path, *config, split=split)
    if allowed_ids is not None:
        allowed_ids = set(map(str, allowed_ids))
        dataset = dataset.filter(lambda row: str(row.get("_id", row.get("id", ""))) in allowed_ids)
    if limit is None or limit == 0 or limit >= len(dataset):
        return dataset
    indices = random.Random(42).sample(range(len(dataset)), limit)
    return dataset.select(indices)

def query_qasper(args, pipeline, out_path="data/qasper/predictions.jsonl"):
    dataset = load_limited_dataset("allenai/qasper", args.split, args.limit)
    with open(out_path, "w") as f:
        for data in tqdm(dataset):
            prompts, full_evidences = get_qasper_prompts(args, data, pipeline, args.evidence_max_len)
            for i, (prompt, full_evidence) in enumerate(zip(prompts, full_evidences)):
                question_id = data["qas"]["question_id"][i] # type: ignore
                response = chat(prompt, model=args.model)
                prediction = get_qasper_prediction(question_id, response, full_evidence)
                f.write(json.dumps(prediction) + "\n")


def get_followup_query(prompt, args):
    """Ask the LLM for a short search query covering what the evidence is missing."""
    instruction = (
        "\n\nThe question above needs multiple reasoning steps. Based on the passages, "
        "write ONE short search query (entity names or key phrases) that would find "
        "the information still missing to answer it. If nothing is missing, reply NONE. "
        "Output only the query."
    )
    response = chat(prompt + instruction, args.model).strip()
    if not response:
        return None
    query = response.splitlines()[0].strip()
    return None if query.upper().startswith("NONE") else query


def query_hotpot(args, pipeline, out_path="data/hotpot/predictions.json"):
    """
    Resumable HotpotQA evaluation.
    - Saves every successful prediction to a JSONL checkpoint.
    - Skips completed examples when restarted.
    - Displays progress and estimated remaining time.
    - Writes the final predictions in the original dictionary format.
    """

    processed = load_processed_split(args.split, "hotpot", PROCESSED_DIR)
    processed_ids = {row["question_id"] for row in processed["questions"]}
    dataset = load_limited_dataset(
        "hotpotqa/hotpot_qa", args.split, args.limit, "fullwiki",
        allowed_ids=processed_ids,
    )
    
    # Separate checkpoint file: one completed example per line
    checkpoint_path = out_path + ".progress.jsonl"
    latency_path = out_path + ".latency.jsonl"

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    
    predictions = {
            "answer": {},
            "sp": {}
        }

    completed_ids = set()
    

    # Load previously completed predictions
    if os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")

        with open(checkpoint_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    example_id = item["id"]

                    predictions["answer"][example_id] = item["answer"]
                    predictions["sp"][example_id] = item["sp"]
                    completed_ids.add(example_id)

                except (json.JSONDecodeError, KeyError) as e:
                    print(f"Skipping invalid checkpoint line: {e}")

    print(f"Total examples: {len(dataset)}")
    print(f"Already completed: {len(completed_ids)}")
    print(f"Remaining: {len(dataset) - len(completed_ids)}")

    # Append new predictions instead of overwriting the checkpoint.
    with open(checkpoint_path, "a", encoding="utf-8") as checkpoint, \
            open(latency_path, "a", encoding="utf-8") as latency_log:
        with tqdm(
            dataset,
            total=len(dataset),
            initial=len(completed_ids),
            desc="HotpotQA evaluation",
            unit="example"
        ) as pbar:

            for data in pbar:

                example_id = data["id"]

                # Skip examples completed in a previous run
                if example_id in completed_ids:
                    continue

                attempt_start = perf_counter()
                attempt_status = "success"
                try:
                    evidence_map = []
                    prompt, evidence_map = get_hotpot_prompt(
                        data, pipeline, args, return_evidence_map=True)

                    # Retrieve each missing hop separately and accumulate its evidence.
                    for _ in range(args.hops - 1):
                        followup = get_followup_query(prompt, args)
                        if not followup:
                            break
                        prompt, evidence_map = get_hotpot_prompt(
                            data, pipeline, args, return_evidence_map=True,
                            retrieval_query=followup, prior_evidence=evidence_map)

                    response = chat(prompt, args.model)

                    prediction = get_hotpot_prediction(example_id, response, evidence_map)

                    answer = prediction["answer"]
                    supporting_facts = prediction["sp"]

                    # Save immediately
                    record = {
                        "id": example_id,
                        "answer": answer,
                        "sp": supporting_facts
                    }

                    checkpoint.write(json.dumps(record, ensure_ascii=False) + "\n")
                    checkpoint.flush()

                    # Only mark completed after the checkpoint is written
                    predictions["answer"][example_id] = answer
                    predictions["sp"][example_id] = supporting_facts
                    completed_ids.add(example_id)

                except Exception as e:
                    attempt_status = "failed"
                    print(f"\nFailed example {example_id}: {e}")
                    print("It will be retried when the script is restarted.")
                finally:
                    elapsed = perf_counter() - attempt_start
                    latency_log.write(json.dumps({
                        "id": example_id,
                        "latency_seconds": elapsed,
                        "status": attempt_status,
                    }, ensure_ascii=False) + "\n")
                    latency_log.flush()

                pbar.set_postfix(
                    completed=len(completed_ids),
                    remaining=len(dataset) - len(completed_ids)
                )

    # Save final predictions in the original format
    temp_path = out_path + ".tmp"

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(
            predictions,
            f,
            indent=2,
            ensure_ascii=False
        )

    os.replace(temp_path, out_path)

    print("\nEvaluation finished!")
    print(f"Completed predictions: {len(completed_ids)}")
    print(f"Final predictions saved to: {out_path}")
    print(f"Checkpoint saved to: {checkpoint_path}")
    print(f"Per-attempt latency log saved to: {latency_path}")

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
                        choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--evidence-max-len", type=int, default=None,
                        help="Optional character limit per QASPER evidence chunk; default: full chunk")
    parser.add_argument("--standardize-answers", action="store_true",
                        help="Use exact Unanswerable/Yes/No output wording for QASPER")

    parser.add_argument("--hops", type=int, default=1,
                        help="Retrieval hops for HotpotQA (1 = single pass)")
    parser.add_argument("--rerank", action="store_true",
                        help="Rerank retrieved candidates with a cross-encoder")
    parser.add_argument("--reranker-model", type=str,
                        default="cross-encoder/ms-marco-MiniLM-L6-v2")
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of samples to run; 0 or omitted means all")

    add_vector_arguments(parser)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.evidence_max_len is not None and args.evidence_max_len < 1:
        parser.error("--evidence-max-len must be positive when supplied")
    return args


def main():
    args = parse_args()

    processed_dir = PROCESSED_DIR

    output_dir = Path("artifacts/dataset_retrieval")
    data = load_processed_split(args.split, args.dataset, processed_dir)
    chunks, _ = prepare_inputs(data)

    pipeline = RetrievalPipeline(
        chunks,
        embedding_model=args.embedding_model,
        cache_dir=str(output_dir / "embeddings"),
        cache_namespace=f"{args.dataset}/{args.split}",
        rerank=args.rerank,
        reranker_model=args.reranker_model,
        **vector_options(args)
    )

    os.makedirs(f"predictions/{args.dataset}", exist_ok=True)

    query_fn = query_qasper if args.dataset == "qasper" else query_hotpot
    suffix = ("_rerank" if args.rerank else "") + f"_hops{args.hops}"
    query_fn(
        args,
        pipeline,
        f"predictions/{args.dataset}/{args.split}_{args.method}{suffix}.jsonl"
    )
    pipeline.close()


if __name__ == "__main__":
    main()
