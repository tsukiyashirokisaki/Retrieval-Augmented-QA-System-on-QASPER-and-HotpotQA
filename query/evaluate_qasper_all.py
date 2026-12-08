"""Build the QASPER report CSVs from completed retrieval and QA summaries.

Run paragraph evidence rescoring first. Older validation runs may also require
the optional answer-recovery audit; no models or scoring are run by this script.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path


METHODS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "reranked": "Hybrid + Reranker"}
RETRIEVAL_FIELDS = ["split", "method", "sampled_questions", "evaluated_questions", "seed",
                    "recall_at_5_pct", "precision_at_5_pct", "mrr_at_5_pct", "mean_latency_ms"]
QA_FIELDS = ["split", "method", "questions", "extractive_f1_pct", "abstractive_f1_pct",
             "yes_no_f1_pct", "unanswerable_f1_pct", "paragraph_projected_evidence_f1_pct",
             "overall_answer_f1_pct"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent(value):
    return f"{100 * value:.2f}"


def retrieval_rows(baseline, reranked):
    keys = ("dataset", "split", "question_ids", "questions", "seed", "top_k", "candidate_k",
            "embedding_model", "dense_backend", "vector_search", "chunks_sha256",
            "questions_sha256", "retrieval_code_sha256", "reranker")
    if any(baseline.get(k) != reranked.get(k) or k not in baseline or k not in reranked for k in keys):
        raise ValueError("Retrieval summaries have different or missing experiment settings")
    if baseline["dataset"] != "qasper" or baseline["top_k"] != 5:
        raise ValueError("The retrieval CSV requires QASPER results with top-k 5")
    rows = []
    for method, label in METHODS.items():
        source = reranked if method == "reranked" else baseline
        result = source["methods"][method]
        metrics = result["metrics"]
        if metrics is None or result["latency"]["queries"] != baseline["questions"]:
            raise ValueError(f"Incomplete retrieval results for {method}")
        rows.append({"split": baseline["split"], "method": label,
                     "sampled_questions": baseline["questions"],
                     "evaluated_questions": result["evaluated_questions"], "seed": baseline["seed"],
                     "recall_at_5_pct": percent(metrics["recall@k"]),
                     "precision_at_5_pct": percent(metrics["precision@k"]),
                     "mrr_at_5_pct": percent(metrics["mrr@k"]),
                     "mean_latency_ms": f"{1000 * result['latency']['mean_seconds']:.2f}"})
    return rows


def qa_rows(split, qa_root, evidence, recovery=None):
    if evidence.get("split", split) != split:
        raise ValueError(f"Evidence split does not match {split}")
    rows = []
    reference = None
    for method, label in METHODS.items():
        folder = qa_root / split / method
        summary_path, manifest_path = folder / "summary.json", folder / "manifest.json"
        summary, manifest = read_json(summary_path), read_json(manifest_path)
        if (not summary["completed"] or summary["predictions"] != summary["expected_questions"]
                or summary["scores"]["Missing predictions"] != 0
                or manifest["split"] != split or manifest["method"] != method):
            raise ValueError(f"Incomplete or mismatched QA run: {folder}")
        settings = {key: value for key, value in manifest.items() if key != "method"}
        if reference is None:
            reference = settings
        elif settings != reference:
            raise ValueError(f"QA run settings differ for {split}/{method}")
        if (evidence["raw_sha256"] != manifest["raw_sha256"]
                or evidence["chunks_sha256"] != manifest["chunks_sha256"]
                or evidence["total_question_count"] != summary["expected_questions"]):
            raise ValueError(f"Evidence inputs do not match {split}/{method}")
        for filename in ("manifest.json", "summary.json", "predictions.jsonl", "responses.jsonl"):
            if evidence["source_sha256"][method][filename] != sha256(folder / filename):
                raise ValueError(f"Evidence source changed: {folder / filename}")
        scores = summary["scores"]
        if recovery is not None:
            audit = recovery["methods"][method]
            if (recovery["raw_sha256"] != manifest["raw_sha256"]
                    or audit["questions"] != summary["expected_questions"]):
                raise ValueError(f"Answer recovery does not match {split}/{method}")
            for filename in ("manifest.json", "summary.json", "predictions.jsonl", "responses.jsonl"):
                if audit["source_sha256"][filename] != sha256(folder / filename):
                    raise ValueError(f"Answer recovery source changed: {folder / filename}")
            scores = audit["recovered_answer_scores"]
        evidence_scores = evidence["methods"][method]
        # Older reports used this key; newer rescores retain recorded selections.
        evidence_key = ("projected_f1_all_recorded_selections"
                        if "projected_f1_all_recorded_selections" in evidence_scores
                        else "projected_f1_all_treating_unparseable_as_empty")
        types = scores["Answer F1 by type"]
        rows.append({"split": split, "method": label, "questions": summary["expected_questions"],
                     "extractive_f1_pct": percent(types["extractive"]),
                     "abstractive_f1_pct": percent(types["abstractive"]),
                     "yes_no_f1_pct": percent(types["boolean"]),
                     "unanswerable_f1_pct": percent(types["none"]),
                     "paragraph_projected_evidence_f1_pct": percent(evidence_scores[evidence_key]),
                     "overall_answer_f1_pct": percent(scores["Answer F1"])})
    return rows


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-summary", type=Path, required=True, help="BM25/dense/hybrid summary.json")
    parser.add_argument("--reranked-summary", type=Path, required=True, help="Reranked retrieval summary.json")
    parser.add_argument("--qa-root", type=Path, required=True, help="Directory containing validation/ and test/ QA runs")
    parser.add_argument("--validation-evidence", type=Path, required=True, help="Validation paragraph evidence summary.json")
    parser.add_argument("--test-evidence", type=Path, required=True, help="Test paragraph evidence summary.json")
    parser.add_argument("--validation-answer-recovery", type=Path, help="Optional legacy validation answer-recovery audit.json")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qasper_csv"), help="New output directory")
    args = parser.parse_args()

    retrieval = retrieval_rows(read_json(args.retrieval_summary), read_json(args.reranked_summary))
    recovery = read_json(args.validation_answer_recovery) if args.validation_answer_recovery else None
    qa = qa_rows("validation", args.qa_root, read_json(args.validation_evidence), recovery)
    qa += qa_rows("test", args.qa_root, read_json(args.test_evidence))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.output_dir / "qasper_retrieval.csv", args.output_dir / "qasper_end_to_end.csv"]
    if any(path.exists() for path in paths):
        parser.error("Output CSV already exists; choose a fresh --output-dir")
    write_csv(paths[0], RETRIEVAL_FIELDS, retrieval)
    write_csv(paths[1], QA_FIELDS, qa)
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
