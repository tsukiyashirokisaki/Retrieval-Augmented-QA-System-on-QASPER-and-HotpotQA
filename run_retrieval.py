"""Run retrieval and evidence metrics on preprocessed QASPER/HotpotQA data."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

from data_preprocessing.load_processed_data import PROCESSED_DIR, load_processed_split
from evaluation.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank
from retrieval.pipeline import RetrievalPipeline


def prepare_inputs(data):
    chunks = [{**c, "document_id": c["doc_id"]} for c in data["chunks"]]
    gold = defaultdict(set)
    for row in data["evidence"]:
        gold[row["question_id"]].update(
            row.get("matched_chunk_ids", []) or row.get("evidence_chunk_ids", []))
    questions = [{**q, "relevant_chunk_ids": sorted(gold[q["question_id"]])}
                 for q in data["questions"]]
    return chunks, questions


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace") # type: ignore
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["qasper", "hotpot"], default="qasper")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid", "all"], default="bm25")
    parser.add_argument("--limit", type=int, default=5, help="Questions to run; 0 means all")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--embedding-model", default="embeddinggemma:300m")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/dataset_retrieval"))
    args = parser.parse_args()
    if args.top_k < 1 or args.candidate_k < 1 or args.limit < 0:
        parser.error("top-k/candidate-k must be positive; limit cannot be negative")
    try:
        data = load_processed_split(args.split, args.dataset, args.processed_dir)
    except FileNotFoundError as exc:
        script = "prepare_qasper.py" if args.dataset == "qasper" else "prepare_hotpotqa.py"
        parser.exit(1, f"{exc}\nGenerate the processed dataset first:\n  python data_preprocessing/{script}\n")
    chunks, questions = prepare_inputs(data)
    if args.limit:
        questions = questions[:args.limit]
    if not questions:
        parser.error("The selected split contains no questions")
    output_dir = args.output_dir / args.dataset / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = RetrievalPipeline(chunks, embedding_model=args.embedding_model,
                                 cache_dir=str(args.output_dir / "embeddings"),
                                 cache_namespace=f"{args.dataset}/{args.split}")
    methods = ["bm25", "dense", "hybrid"] if args.method == "all" else [args.method]
    print(f"Loaded {len(chunks)} chunks; running {len(questions)} questions.")
    print("QASPER searches the question's paper; HotpotQA searches the entire split corpus.")
    summary = {"dataset": args.dataset, "split": args.split, "top_k": args.top_k,
               "questions": len(questions), "methods": {}}
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as output:
        for method in methods:
            scores = []
            for q in questions:
                start = perf_counter()
                hits = pipeline.search(q["question"], top_k=args.top_k, method=method,
                    document_id=q.get("doc_id") if args.dataset == "qasper" else None,
                    candidate_k=args.candidate_k)
                elapsed = perf_counter() - start
                gold = q["relevant_chunk_ids"]
                metrics = None
                if gold:
                    metrics = {"recall@k": recall_at_k(hits, gold, args.top_k),
                               "precision@k": precision_at_k(hits, gold, args.top_k),
                               "mrr@k": reciprocal_rank(hits, gold, args.top_k)}
                    scores.append(metrics)
                print(f"\n{method.upper()} | {q['question_id']} | {elapsed:.3f}s\n{q['question']}")
                for hit in hits:
                    print(f"  #{hit['rank']} score={hit['score']:.4f} | {hit['chunk_id']}")
                    print(f"    {hit['text'][:250]}")
                output.write(json.dumps({"question_id": q["question_id"],
                    "question": q["question"], "method": method, "latency_seconds": elapsed,
                    "relevant_chunk_ids": gold, "metrics": metrics, "hits": hits},
                    ensure_ascii=False) + "\n")
                output.flush()
            summary["methods"][method] = {
                "evaluated_questions": len(scores),
                "questions_without_mapped_evidence": len(questions) - len(scores),
                "metrics": {key: sum(s[key] for s in scores) / len(scores)
                            for key in scores[0]} if scores else None}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    print(f"Saved results to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
