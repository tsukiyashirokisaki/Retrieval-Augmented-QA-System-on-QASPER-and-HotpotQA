"""Build QASPER validation tables after all PACE jobs have completed."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = read(args.run_dir / "retrieval_retrieval/qasper/validation/summary.json")
    reranked = read(args.run_dir / "retrieval_reranked/qasper/validation/summary.json")
    for key in ("question_ids", "top_k", "candidate_k", "embedding_model", "dense_backend", "vector_search",
                "chunks_sha256", "questions_sha256", "retrieval_code_sha256", "reranker"):
        if baseline[key] != reranked[key]:
            raise ValueError(f"Retrieval runs differ in {key}")
    methods = ["bm25", "dense", "hybrid", "reranked"]
    qa = {method: read(args.run_dir / "qa/validation" / method / "summary.json") for method in methods}
    manifests = {method: read(args.run_dir / "qa/validation" / method / "manifest.json") for method in methods}
    if not all(row["completed"] and row["predictions"] == row["expected_questions"] for row in qa.values()):
        raise ValueError("End-to-end runs are incomplete; resume them before making a table")
    reference = {k: v for k, v in manifests["bm25"].items() if k != "method"}
    if any({k: v for k, v in manifest.items() if k != "method"} != reference for manifest in manifests.values()):
        raise ValueError("QA manifests differ beyond the retrieval method")
    for key in ("embedding_model", "dense_backend", "vector_search", "top_k", "candidate_k", "chunks_sha256", "retrieval_code_sha256", "reranker"):
        if baseline[key] != reference[key]:
            raise ValueError(f"Retrieval and QA runs differ in {key}")
    results = {**baseline["methods"], **reranked["methods"]}
    lines = ["# QASPER validation results", "", "## Retrieval", "",
             f"{baseline['questions']} sampled questions; seed {baseline['seed']}; "
             f"top-k {baseline['top_k']}; candidate-k {baseline['candidate_k']}; "
             f"{baseline['dense_backend']} {baseline['vector_search']} search.", "",
             "| Method | Recall@5 (%) | Precision@5 (%) | MRR@5 (%) | Mean latency (ms) | Scored questions |",
             "|---|---:|---:|---:|---:|---:|"]
    for method in methods:
        result = results[method]
        score = result["metrics"]
        if score is None:
            raise ValueError(f"No scored retrieval questions for {method}")
        lines.append(f"| {method} | {100*score['recall@k']:.2f} | {100*score['precision@k']:.2f} | "
                     f"{100*score['mrr@k']:.2f} | {1000*result['latency']['mean_seconds']:.2f} | {result['evaluated_questions']} |")
    lines += ["", "Latency excludes setup and warmup; questions without mapped gold evidence are excluded from quality averages.",
              "", "## End-to-end QA", "",
              f"Full validation split: {qa['bm25']['expected_questions']} questions. "
              f"Generator: `{reference['model']}`. Prompt: {reference['prompt']}.", "",
              "| Method | Answer F1 (%) | Evidence F1 (%) | Extractive F1 (%) | Abstractive F1 (%) | Yes/No F1 (%) | Unanswerable F1 (%) | Empty answers |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in methods:
        result = qa[method]
        score = result["scores"]
        types = score["Answer F1 by type"]
        lines.append(f"| {method} | {100*score['Answer F1']:.2f} | {100*score['Evidence F1']:.2f} | "
                     f"{100*types['extractive']:.2f} | {100*types['abstractive']:.2f} | "
                     f"{100*types['boolean']:.2f} | {100*types['none']:.2f} | {result['empty_answers']} |")
    lines += ["", "Answer-type scores use the answer type of the highest-scoring reference for each question, as in the existing evaluator; type group sizes can differ between methods."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
