"""Conservatively rescore answers lost to evidence parsing; never change source results.

Only valid JSON objects with a nonempty string answer are recovered. Evidence is
not rescored because the original ranked candidate lists were not saved.
"""
import argparse
import hashlib
import json
from pathlib import Path

from query.evaluate_qasper import evaluate, get_answers_and_evidence


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = {row["question_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate question IDs in {path}")
    return result


def answer_scores(scores):
    return {"Answer F1": scores["Answer F1"], "Answer F1 by type": scores["Answer F1 by type"]}


def full_split_scores_match(current, saved, question_count):
    """Compare scores from evaluators before and after the question-count field."""
    current, saved = dict(current), dict(saved)
    for scores in (current, saved):
        if scores.pop("Evaluated questions", question_count) != question_count:
            return False
    return current == saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    gold = get_answers_and_evidence(list(raw.values()) if isinstance(raw, dict) else raw, False)
    results = {}
    for method in ("bm25", "dense", "hybrid", "reranked"):
        folder = args.input_root / method
        manifest_path, summary_path = folder / "manifest.json", folder / "summary.json"
        predictions_path, responses_path = folder / "predictions.jsonl", folder / "responses.jsonl"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not summary.get("completed") or manifest.get("raw_sha256") != sha256(args.raw):
            raise ValueError(f"Incomplete run or mismatched source data: {folder}")
        rows, responses = read_jsonl(predictions_path), read_jsonl(responses_path)
        if set(rows) != set(gold) or set(responses) != set(gold):
            raise ValueError(f"Gold, prediction, and response question IDs differ: {folder}")
        original = {qid: {"answer": row["predicted_answer"], "evidence": row["predicted_evidence"]}
                    for qid, row in rows.items()}
        if not full_split_scores_match(evaluate(gold, original), summary["scores"], len(gold)):
            raise ValueError(f"Saved scores do not match current evaluator: {folder}")
        corrected = {qid: dict(row) for qid, row in original.items()}
        recovered, unresolved = [], []
        for qid, row in rows.items():
            if row["predicted_answer"]:
                continue
            try:
                value = json.loads(responses[qid]["response"])
                answer = value.get("predicted_answer") if isinstance(value, dict) else None
            except (json.JSONDecodeError, TypeError):
                answer = None
            if isinstance(answer, str) and answer.strip():
                corrected[qid]["answer"] = answer
                recovered.append({"question_id": qid, "answer": answer})
            else:
                unresolved.append(qid)
        results[method] = {
            "questions": len(gold), "original_empty_answers": summary["empty_answers"],
            "recovered_answers": recovered, "unresolved_question_ids": unresolved,
            "original_answer_scores": answer_scores(summary["scores"]),
            "recovered_answer_scores": answer_scores(evaluate(gold, corrected)),
            "source_sha256": {p.name: sha256(p) for p in
                              (manifest_path, summary_path, predictions_path, responses_path)},
        }
    output = {"methodology": "Only recover nonempty answers from valid JSON; original evidence is not rescored.",
              "raw_sha256": sha256(args.raw), "methods": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Saved answer-only recovery audit to {args.output}")
    for method, result in results.items():
        print(f"{method}: recovered {len(result['recovered_answers'])}, "
              f"unresolved {len(result['unresolved_question_ids'])}, "
              f"Answer F1 {result['original_answer_scores']['Answer F1']:.4f} -> "
              f"{result['recovered_answer_scores']['Answer F1']:.4f}")


if __name__ == "__main__":
    main()
