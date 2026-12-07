"""Run retrieval and evidence metrics on preprocessed QASPER/HotpotQA data."""
import argparse
from collections import defaultdict
import hashlib
import json
import random
from statistics import mean
from pathlib import Path
import sys
from time import perf_counter

from data_preprocessing.load_processed_data import PROCESSED_DIR, load_processed_split
from evaluation.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank
from retrieval.pipeline import RetrievalPipeline
from query.llm_utils import chat
from retrieval.reranker import add_reranker_arguments, reranker_options
from retrieval.vector_db import add_vector_arguments, vector_options


def prepare_inputs(data):
    chunks = [{**c, "document_id": c["doc_id"]} for c in data["chunks"]]
    gold = defaultdict(set)
    for row in data["evidence"]:
        gold[row["question_id"]].update(
            row.get("matched_chunk_ids", []) or row.get("evidence_chunk_ids", []))
    questions = [{**q, "relevant_chunk_ids": sorted(gold[q["question_id"]])}
                 for q in data["questions"]]
    return chunks, questions


def multihop_search(pipeline, q, args, method, document_id):
    def search(query):
        return pipeline.search(query, top_k=args.top_k, method=method,
                               document_id=document_id, candidate_k=args.candidate_k)
    hits = search(q["question"])
    query = q["question"]
    for _ in range(args.hops - 1):
        passages = "\n".join(f"- {h['text']}" for h in hits)
        prompt = f"Question: {query}\n\nPassages:\n{passages}"
        instruction = ("\n\nThe question above needs multiple reasoning steps. Based on the passages, "
                       "write ONE short search query (entity names or key phrases) that would find "
                       "the information still missing to answer it. If nothing is missing, reply NONE. "
                       "Output only the query.")
        resp = chat(prompt + instruction, args.model).strip()
        followup = resp.splitlines()[0].strip() if resp else ""
        if not followup or followup.upper().startswith("NONE"):
            break
        query = f"{query} {followup}"
        hits = search(query)
    return hits


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace") # type: ignore
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["qasper", "hotpot"], default="qasper")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid", "reranked", "all"], default="bm25")
    add_reranker_arguments(parser)
    add_vector_arguments(parser)
    parser.add_argument("--limit", type=int, default=5, help="Questions to run; 0 means all")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--embedding-model", default="embeddinggemma:300m")
    parser.add_argument("--embedding-cache-dir", type=Path, help="Reuse embeddings independently of result location")
    parser.add_argument("--require-cache", action="store_true", help="Stop instead of rebuilding missing corpus embeddings")
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling the shared question subset")
    parser.add_argument("--warmup", type=int, default=1, help="Unscored searches per method before timing")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/dataset_retrieval"))
    parser.add_argument("--resume", action="store_true", help="Continue from an existing results.jsonl instead of overwriting it")
    parser.add_argument("--rerank", action="store_true",help="Rerank candidates with a cross-encoder")
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--hops", type=int, default=1, help="Retrieval hops (1 = single pass)")
    parser.add_argument("--model", default="gemma4:e4b", help="LLM for follow-up queries")
    
    args = parser.parse_args()
    if not 1 <= args.vector_ef_search <= 1000:
        parser.error("vector-ef-search must be between 1 and 1000")
    if args.top_k < 1 or args.candidate_k < 1 or args.limit < 0:
        parser.error("top-k/candidate-k must be positive; limit cannot be negative")
    if args.warmup < 0:
        parser.error("warmup cannot be negative")
    data_split = args.split
    if args.split == "validation" and not (args.processed_dir / args.dataset / data_split).is_dir():
        if (args.processed_dir / args.dataset / "dev").is_dir():
            data_split = "dev"
    try:
        data = load_processed_split(data_split, args.dataset, args.processed_dir)
    except FileNotFoundError as exc:
        script = "prepare_qasper.py" if args.dataset == "qasper" else "prepare_hotpotqa.py"
        parser.exit(1, f"{exc}\nGenerate the processed dataset first:\n  python data_preprocessing/{script}\n")
    chunks, questions = prepare_inputs(data)
    questions = sorted(questions, key=lambda q: q["question_id"])
    if args.limit:
        questions = random.Random(args.seed).sample(questions, min(args.limit, len(questions)))
    if not questions:
        parser.error("The selected split contains no questions")
    output_dir = args.output_dir / args.dataset / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.embedding_cache_dir or args.output_dir / "embeddings"
    namespace = f"{args.dataset}/{args.split}"
    methods = ["bm25", "dense", "hybrid"] if args.method == "all" else [args.method]
    if args.require_cache and args.dense_backend == "numpy" and any(m in methods for m in ("dense", "hybrid", "reranked")):
        from retrieval.dense import DenseRetriever
        signature = DenseRetriever.cache_signature(args.embedding_model, namespace)
        legacy = hashlib.sha256(json.dumps([args.embedding_model,
            [(c["chunk_id"], c["text"]) for c in chunks]], ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
        if not any((cache_dir / f"embeddings_{key}.npy").exists() for key in (signature, legacy)):
            parser.error(f"No matching embedding cache in {cache_dir}; stopped without rebuilding embeddings")
    start = perf_counter()
    pipeline = RetrievalPipeline(chunks, embedding_model=args.embedding_model,
                             cache_dir=str(cache_dir), cache_namespace=namespace,
                             rerank=args.rerank, reranker_model=args.reranker_model)
    bm25_setup = perf_counter() - start
    print(f"Loaded {len(chunks)} chunks; running {len(questions)} questions.")
    print("QASPER searches the question's paper; HotpotQA searches the entire split corpus.")
    summary = {"dataset": args.dataset, "split": args.split, "processed_split": data_split,
               "top_k": args.top_k, "candidate_k": args.candidate_k,
               "questions": len(questions), "corpus_chunks": len(chunks), "seed": args.seed,
               "question_ids": [q["question_id"] for q in questions],
               "embedding_model": args.embedding_model, "embedding_cache_dir": str(cache_dir),
               **vector_options(args), "reranker": reranker_options(args),
               "chunks_sha256": hashlib.sha256(json.dumps(chunks, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
               "questions_sha256": hashlib.sha256(json.dumps(questions, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
               "retrieval_code_sha256": hashlib.sha256(b"\n".join(
                   (Path(__file__).resolve().parent / "retrieval" / name).read_bytes()
                   for name in ("pipeline.py", "dense.py", "bm25.py", "fusion.py", "reranker.py", "vector_db.py"))).hexdigest(),
               "warmup": args.warmup, "bm25_index_setup_seconds": bm25_setup,
               "notes": "Retrieval only. MRR is truncated at k. Questions without mapped evidence are excluded from quality averages. Query latency excludes corpus index setup and warmups.",
               "methods": {}}
    if any(m in methods for m in ("dense", "hybrid", "reranked")):
        start = perf_counter()
        pipeline._get_dense()
        summary["dense_index_setup_seconds"] = perf_counter() - start
    if "reranked" in methods:
        start = perf_counter()
        pipeline._get_reranker()
        summary["reranker_setup_seconds"] = perf_counter() - start
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    results_path = output_dir / "results.jsonl"
    prior = []
    if args.resume and results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            try:
                prior.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # drops a line cut off by the crash
        with results_path.open("w", encoding="utf-8") as f:
            for row in prior:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Resuming: {len(prior)} results already saved.")

    with results_path.open("a" if args.resume else "w", encoding="utf-8") as output:
        for method in methods:
            rows = [r for r in prior if r["method"] == method]
            done_ids = {r["question_id"] for r in rows}
            scores = [r["metrics"] for r in rows if r["metrics"]]
            latencies = [r["latency_seconds"] for r in rows]
            q = questions[0]
            for _ in range(args.warmup):
                multihop_search(pipeline, q, args, method,
                    q.get("doc_id") if args.dataset == "qasper" else None)
            for q in questions:
                if q["question_id"] in done_ids:
                    continue
                start = perf_counter()
                hits = multihop_search(pipeline, q, args, method,
                       q.get("doc_id") if args.dataset == "qasper" else None)
                elapsed = perf_counter() - start
                latencies.append(elapsed)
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
                "latency": {"queries": len(latencies), "mean_seconds": mean(latencies)},
                "metrics": {key: sum(s[key] for s in scores) / len(scores)
                            for key in scores[0]} if scores else None}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pipeline.close()
    print("\n" + json.dumps(summary, indent=2))
    print(f"Saved results to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
