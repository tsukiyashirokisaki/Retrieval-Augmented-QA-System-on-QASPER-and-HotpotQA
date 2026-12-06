"""Full-split QASPER answer/evidence F1, reusing the team's prompt and evaluator.

One invocation evaluates one split/method. Resubmit identical settings to resume.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from data_preprocessing.load_processed_data import PROCESSED_DIR, load_processed_split
from query.evaluate_qasper import evaluate, get_answers_and_evidence
from query.llm_utils import chat, get_qasper_prediction
from retrieval.dense import DenseRetriever
from retrieval.pipeline import RetrievalPipeline
from query.pipeline import get_qasper_prompts
from run_retrieval import prepare_inputs
from retrieval.reranker import add_reranker_arguments, reranker_options
from retrieval.vector_db import add_vector_arguments, vector_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["train", "validation", "test"])
    parser.add_argument("--method", required=True, choices=["bm25", "dense", "hybrid", "reranked"])
    add_reranker_arguments(parser)
    add_vector_arguments(parser)
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--embedding-model", default="embeddinggemma:300m")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--evidence-max-len", type=int, default=None,
                        help="Optional character limit per evidence chunk; default: full chunk")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--standardize-answers", action="store_true",
                        help="Use the revised exact Unanswerable/Yes/No prompt")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=Path("data_preprocessing/data/raw/qasper"))
    parser.add_argument("--embedding-cache-dir", type=Path, default=Path("artifacts/dataset_retrieval/embeddings"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 1 <= args.vector_ef_search <= 1000:
        parser.error("vector-ef-search must be between 1 and 1000")
    if args.output_dir is None:
        args.output_dir = Path("results/qasper_full_standardized" if args.standardize_answers else "results/qasper_full")
    if min(args.top_k, args.candidate_k, args.max_tokens) < 1 or (
            args.evidence_max_len is not None and args.evidence_max_len < 1):
        parser.error("Retrieval and generation limits must be positive")
    split = args.split
    if split == "validation" and not (args.processed_dir / "qasper" / split).is_dir():
        split = "dev"
    names = [f"qasper-{args.split}-v0.3.json"]
    if args.split == "validation":
        names.append("qasper-dev-v0.3.json")
    raw_path = next((args.raw_dir / n for n in names if (args.raw_dir / n).exists()), None)
    if raw_path is None:
        parser.error(f"Missing raw QASPER split in {args.raw_dir}")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    papers = [{**p, "id": str(p.get("id") or p.get("paper_id") or key)}
              for key, p in raw.items()] if isinstance(raw, dict) else raw
    if not all(isinstance(p.get("qas"), dict) for p in papers):
        parser.error("This runner expects the team's Hugging Face-style qas records")
    gold = get_answers_and_evidence(papers, False)
    data = load_processed_split(split, "qasper", args.processed_dir)
    chunks, questions = prepare_inputs(data)
    if {q["question_id"] for q in questions} != set(gold):
        parser.error("Raw and processed question IDs differ; use matching full-split preprocessing outputs")
    missing_docs = {p["id"] for p in papers} - {c["doc_id"] for c in chunks}
    if missing_docs:
        parser.error(f"{len(missing_docs)} source papers have no chunks; check matching preprocessing")
    # Require existing embeddings: a full QA run must not silently rebuild them.
    if args.method != "bm25" and args.dense_backend == "numpy":
        identity = DenseRetriever.cache_signature(args.embedding_model, f"qasper/{args.split}")
        legacy = hashlib.sha256(json.dumps([args.embedding_model,
            [(c["chunk_id"], c["text"]) for c in chunks]], ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
        if not any((args.embedding_cache_dir / f"embeddings_{key}.npy").exists() for key in (identity, legacy)):
            parser.error("Matching corpus embeddings not found; specify --embedding-cache-dir")
    folder = args.output_dir / args.split / args.method
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"split": args.split, "method": args.method, "model": args.model,
                "embedding_model": args.embedding_model, "top_k": args.top_k,
                **vector_options(args), "reranker": reranker_options(args),
                "candidate_k": args.candidate_k, "evidence_max_len": args.evidence_max_len,
                "max_tokens": args.max_tokens, "temperature": 0.0, "full_split_questions": len(gold),
                "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                "chunks_sha256": hashlib.sha256(json.dumps(chunks, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
                "prompt": ("team evidence-index prompt v2: exact abstention and boolean wording"
                           if args.standardize_answers else "team title+abstract+evidence-index prompt v1")
                          + ("; full chunks" if args.evidence_max_len is None
                             else f"; max {args.evidence_max_len} characters per chunk"),
                "prompt_code_sha256": hashlib.sha256(b"\n".join(
                    (Path(__file__).resolve().parent / "query" / name).read_bytes()
                    for name in ("prompts.py", "pipeline.py", "llm_utils.py"))).hexdigest(),
                "retrieval_code_sha256": hashlib.sha256(b"\n".join(
                    (Path(__file__).resolve().parent / "retrieval" / name).read_bytes()
                    for name in ("pipeline.py", "dense.py", "bm25.py", "fusion.py", "reranker.py", "vector_db.py"))).hexdigest()}
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        parser.error("Existing results use different settings/inputs; choose a fresh --output-dir")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    predictions, invalid = {}, 0
    prediction_path = folder / "predictions.jsonl"
    responses_path = folder / "responses.jsonl"
    if prediction_path.exists():
        for line in prediction_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["question_id"] not in gold or row["question_id"] in predictions:
                parser.error("Prediction file has unknown or duplicate question IDs")
            predictions[row["question_id"]] = {"answer": row["predicted_answer"], "evidence": row["predicted_evidence"]}
            invalid += int(not row["predicted_answer"])
    def save_summary():
        summary = {"completed": len(predictions) == len(gold), "expected_questions": len(gold),
                   "predictions": len(predictions), "empty_answers": invalid,
                   "scores": evaluate(gold, predictions)}
        temporary = folder / "summary.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        temporary.replace(folder / "summary.json")
    if len(predictions) == len(gold):
        save_summary()
        print(f"Already complete: {folder / 'summary.json'}", flush=True)
        return
    pipeline = RetrievalPipeline(chunks, embedding_model=args.embedding_model,
                                 cache_dir=str(args.embedding_cache_dir),
                                 cache_namespace=f"qasper/{args.split}",
                                 **vector_options(args), **reranker_options(args))
    print(f"{args.split}/{args.method}: resuming {len(predictions)}/{len(gold)} questions | model={args.model}", flush=True)
    save_summary()
    with prediction_path.open("a", encoding="utf-8") as output, responses_path.open("a", encoding="utf-8") as responses:
        for paper in papers:
            if all(qid in predictions for qid in paper["qas"]["question_id"]):
                continue
            prompts, evidence = get_qasper_prompts(args, paper, pipeline, args.evidence_max_len)
            for qid, prompt, full_evidence in zip(paper["qas"]["question_id"], prompts, evidence):
                if qid in predictions:
                    continue
                response = chat(prompt, model=args.model, temperature=0.0, max_tokens=args.max_tokens)
                row = get_qasper_prediction(qid, response, full_evidence)
                responses.write(json.dumps({"question_id": qid, "response": response}, ensure_ascii=False) + "\n")
                responses.flush()
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                os.fsync(output.fileno())
                predictions[qid] = {"answer": row["predicted_answer"], "evidence": row["predicted_evidence"]}
                invalid += int(not row["predicted_answer"])
                print(f"{args.split}/{args.method}: {len(predictions)}/{len(gold)}", flush=True)
            save_summary()
    save_summary()
    pipeline.close()
    print(f"Complete: {folder / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
