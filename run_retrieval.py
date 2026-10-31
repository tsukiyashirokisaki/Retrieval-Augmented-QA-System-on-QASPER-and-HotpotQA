"""Run retrieval and evidence metrics on preprocessed QASPER/HotpotQA data."""
import argparse
from collections import defaultdict
import json
import random
from pathlib import Path
import sys
from time import perf_counter

from data_preprocessing.load_processed_data import PROCESSED_DIR, load_processed_split
from evaluation.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank
from retrieval.pipeline import RetrievalPipeline
from end_to_end import generate, latency_summary, load_qasper_gold, score_qasper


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
    parser.add_argument("--split", choices=["train", "dev", "validation", "test"], default="dev")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid", "all"], default="bm25")
    parser.add_argument("--limit", type=int, default=5, help="Questions to run; 0 means all")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--embedding-model", default="qwen3-embedding:8b")
    parser.add_argument("--embedding-batch-size", type=int, default=16,
                        help="Chunks per embedding request; completed batches are checkpointed")
    parser.add_argument("--embedding-cache-dir", type=Path,
                        help="Shared cache folder; defaults to <output-dir>/embeddings")
    parser.add_argument("--end-to-end", action="store_true", help="Generate QASPER answers and score official Answer/Evidence F1")
    parser.add_argument("--llm-model", default="qwen3:8b")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42, help="Seed for the shared random question subset")
    parser.add_argument("--warmup", type=int, default=1, help="Unscored query warmups per method, including generation when enabled")
    parser.add_argument("--gold", type=Path, help="Raw QASPER JSON, defaults to the dataset's raw split")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/dataset_retrieval"))
    args = parser.parse_args()
    if args.embedding_batch_size < 1:
        parser.error("--embedding-batch-size must be positive")
    if args.top_k < 1 or args.candidate_k < 1 or args.limit < 0:
        parser.error("top-k/candidate-k must be positive; limit cannot be negative")
    if args.max_tokens < 1 or args.warmup < 0:
        parser.error("max-tokens must be positive; warmup cannot be negative")
    if args.end_to_end and args.dataset != "qasper":
        parser.error("End-to-end scoring currently supports QASPER; HotpotQA remains retrieval-only. Spider 2.0 is not implemented.")
    try:
        data = load_processed_split(args.split, args.dataset, args.processed_dir)
    except FileNotFoundError as exc:
        script = "prepare_qasper.py" if args.dataset == "qasper" else "prepare_hotpotqa.py"
        parser.exit(1, f"{exc}\nGenerate the processed dataset first:\n  python data_preprocessing/{script}\n")
    chunks, questions = prepare_inputs(data)
    # A deterministic random subset is shared by every retrieval method.
    questions = sorted(questions, key=lambda q: q["question_id"])
    if args.limit:
        questions = random.Random(args.seed).sample(questions, min(args.limit, len(questions)))
    if not questions:
        parser.error("The selected split contains no questions")
    qasper_gold, raw_paragraphs = {}, {}
    if args.end_to_end:
        raw_split = "dev" if args.split == "validation" else args.split
        gold_path = args.gold or (Path(__file__).resolve().parent / "data_preprocessing" /
                                  "data" / "raw" / "qasper" / f"qasper-{raw_split}-v0.3.json")
        try:
            all_gold, raw_paragraphs = load_qasper_gold(gold_path)
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot load raw QASPER references: {exc}. Supply --gold PATH.")
        missing = [q["question_id"] for q in questions if q["question_id"] not in all_gold]
        if missing:
            parser.error(f"Raw gold is missing references for {len(missing)} selected questions")
        qasper_gold = {q["question_id"]: all_gold[q["question_id"]] for q in questions}
    output_dir = args.output_dir / args.dataset / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_start = perf_counter()
    pipeline = RetrievalPipeline(chunks, embedding_model=args.embedding_model,
                                 cache_dir=str(args.embedding_cache_dir or args.output_dir / "embeddings"),
                                 embedding_batch_size=args.embedding_batch_size)
    bm25_setup = perf_counter() - setup_start
    methods = ["bm25", "dense", "hybrid"] if args.method == "all" else [args.method]
    print(f"Loaded {len(chunks)} chunks; running {len(questions)} questions.")
    print("QASPER searches the question's paper; HotpotQA searches the entire split corpus.")
    summary = {"dataset": args.dataset, "split": args.split, "top_k": args.top_k,
               "questions": len(questions), "seed": args.seed,
               "embedding_batch_size": args.embedding_batch_size,
               "embedding_cache_dir": str(args.embedding_cache_dir or args.output_dir / "embeddings"),
               "question_ids": [q["question_id"] for q in questions],
               "end_to_end": args.end_to_end, "embedding_model": args.embedding_model,
               "llm_model": args.llm_model if args.end_to_end else None,
               "temperature": 0.0 if args.end_to_end else None,
               "candidate_k": args.candidate_k,
               "max_tokens": args.max_tokens, "warmup_queries_per_method": args.warmup,
               "bm25_index_setup_seconds": bm25_setup,
               "metric_notes": {
                   "retrieval": "Chunk-level labels unioned across annotations; no mapped evidence excluded.",
                   "mrr@k": "Reciprocal rank truncated at top_k, not full-ranking MRR.",
                   "answer_quality": "QASPER evaluator: best reference Answer F1 and paragraph Evidence F1; all selected questions included.",
                   "latency": "Wall-clock seconds, excludes data loading, index setup, warmups, scoring and result serialization. End-to-end includes prompt building, generation and parsing.",
                   "evidence": "Original text paragraphs selected via retrieved paragraph IDs; figure/table evidence is not indexed. No LLM judge or Spider SQL execution evaluation.",
                   "sampling": "Seeded random subset, not stratified; same question IDs across methods. Small smoke runs do not establish stable p95 latency.",
               }, "methods": {}}
    if any(m in methods for m in ("dense", "hybrid")):
        setup_start = perf_counter()
        # Build/load the corpus embeddings before query timing, not inside query 1.
        pipeline._get_dense()
        summary["dense_index_setup_seconds"] = perf_counter() - setup_start
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as output:
        for method in methods:
            scores = []
            predictions = {}
            timings = {"retrieval": [], "generation": [], "end_to_end": []}
            parse_errors = 0
            warm_start = perf_counter()
            for _ in range(args.warmup):
                q = questions[0]
                warm_hits = pipeline.search(q["question"], top_k=args.top_k, method=method,
                    document_id=q.get("doc_id") if args.dataset == "qasper" else None,
                    candidate_k=args.candidate_k)
                if args.end_to_end:
                    generate(q["question"], warm_hits, raw_paragraphs, args.llm_model, args.max_tokens)
            warmup_seconds = perf_counter() - warm_start
            for q in questions:
                start = perf_counter()
                hits = pipeline.search(q["question"], top_k=args.top_k, method=method,
                    document_id=q.get("doc_id") if args.dataset == "qasper" else None,
                    candidate_k=args.candidate_k)
                elapsed = perf_counter() - start
                generation_seconds, end_to_end_seconds = None, None
                prediction, response, parse_error, answer_metrics = None, None, None, None
                if args.end_to_end:
                    generation_start = perf_counter()
                    prediction, response, parse_error = generate(
                        q["question"], hits, raw_paragraphs, args.llm_model, args.max_tokens)
                    end = perf_counter()
                    generation_seconds, end_to_end_seconds = end - generation_start, end - start
                    predictions[q["question_id"]] = prediction
                    parse_errors += int(parse_error is not None)
                    answer_metrics = score_qasper({q["question_id"]: qasper_gold[q["question_id"]]},
                                                 {q["question_id"]: prediction})
                    timings["generation"].append(generation_seconds)
                    timings["end_to_end"].append(end_to_end_seconds)
                timings["retrieval"].append(elapsed)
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
                if prediction is not None:
                    print(f"  Answer: {prediction['answer']} | Answer F1: {answer_metrics['Answer F1']:.3f}")
                output.write(json.dumps({"question_id": q["question_id"],
                    "question": q["question"], "method": method, "latency_seconds": elapsed,
                    "latency": {"retrieval_seconds": elapsed, "generation_seconds": generation_seconds,
                                "end_to_end_seconds": end_to_end_seconds},
                    "prediction": prediction, "raw_response": response,
                    "parse_error": parse_error, "answer_quality": answer_metrics,
                    "relevant_chunk_ids": gold, "metrics": metrics, "hits": hits},
                    ensure_ascii=False) + "\n")
                output.flush()
            summary["methods"][method] = {
                "evaluated_questions": len(scores),
                "questions_without_mapped_evidence": len(questions) - len(scores),
                "warmup_seconds": warmup_seconds,
                "latency": {stage: latency_summary(values) for stage, values in timings.items()},
                "answer_quality": score_qasper(qasper_gold, predictions) if args.end_to_end else None,
                "invalid_generation_responses": parse_errors,
                "metrics": {key: sum(s[key] for s in scores) / len(scores)
                            for key in scores[0]} if scores else None}
            if args.end_to_end:
                with (output_dir / f"predictions_{method}.jsonl").open("w", encoding="utf-8") as pred_file:
                    for qid, pred in predictions.items():
                        pred_file.write(json.dumps({"question_id": qid, "predicted_answer": pred["answer"],
                                                    "predicted_evidence": pred["evidence"]}, ensure_ascii=False) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    print(f"Saved results to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
