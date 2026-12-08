"""Rescore saved QASPER evidence at paragraph level without rerunning models.

The original files are read only. Predictions with malformed evidence selections
are flagged; a common valid-question subset enables a matched comparison.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

from data_preprocessing.load_processed_data import load_processed_split
from evaluation.qasper_evidence import ParagraphCorpus, best_reference_f1
from query.evaluate_qasper import get_answers_and_evidence, paragraph_f1_score
from run_retrieval import prepare_inputs
from scripts.qasper_recover_answers import read_jsonl, sha256


METHODS = ("bm25", "dense", "hybrid", "reranked")


def selection_was_parsed(response, saved):
    """Check whether the recorded parser resolved all selected indices."""
    try:
        data = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(data, dict) or not isinstance(data.get("predicted_answer"), str):
        return False
    indices = data.get("predicted_evidence")
    if not isinstance(indices, list):
        return False
    newer_parser = "evidence_parse_error" in saved
    if newer_parser and saved["evidence_parse_error"] is not False:
        return False
    for index in indices:
        if newer_parser and isinstance(index, str) and index.isascii() and index.isdecimal():
            continue
        if type(index) is not int or index < 0:
            return False
    return (data["predicted_answer"] == saved["predicted_answer"] and
            len(indices) == len(saved["predicted_evidence"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    gold = get_answers_and_evidence(list(raw.values()) if isinstance(raw, dict) else raw, False)
    processed_split = args.split
    if args.split == "validation" and not (args.processed_dir / "qasper" / "validation").is_dir():
        processed_split = "dev"
    data = load_processed_split(processed_split, "qasper", args.processed_dir)
    chunks, questions = prepare_inputs(data)
    chunk_hash = hashlib.sha256(json.dumps(chunks, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    qdocs = {q["question_id"]: str(q["doc_id"]) for q in questions}
    if len(qdocs) != len(questions) or set(qdocs) != set(gold):
        raise ValueError("Gold and processed question IDs do not match")
    corpus = ParagraphCorpus(chunks)
    gold_units, mapping_counts = {}, Counter()
    for qid, refs in gold.items():
        gold_units[qid] = []
        for ref in refs:
            units, counts = corpus.gold_units(qdocs[qid], ref["evidence"])
            gold_units[qid].append(units)
            mapping_counts.update(counts)

    manifests, originals, records, source_hashes = {}, {}, {}, {}
    for method in METHODS:
        folder = args.input_root / method
        manifest_file, summary_file = folder / "manifest.json", folder / "summary.json"
        predictions_file, responses_file = folder / "predictions.jsonl", folder / "responses.jsonl"
        manifests[method] = json.loads(manifest_file.read_text(encoding="utf-8"))
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        manifest = manifests[method]
        if (not summary.get("completed") or manifest.get("split") != args.split or manifest.get("raw_sha256") != sha256(args.raw)
                or manifest.get("chunks_sha256") != chunk_hash or manifest.get("method") != method):
            raise ValueError(f"Incomplete or mismatched input: {folder}")
        predictions, responses = read_jsonl(predictions_file), read_jsonl(responses_file)
        if set(predictions) != set(gold) or set(responses) != set(gold):
            raise ValueError(f"Question IDs differ: {folder}")
        originals[method] = summary["scores"]["Evidence F1"]
        source_hashes[method] = {p.name: sha256(p) for p in
                                 (manifest_file, summary_file, predictions_file, responses_file)}
        records[method] = {}
        for qid, prediction in predictions.items():
            selected = prediction["predicted_evidence"]
            projected, partial = corpus.project(qdocs[qid], selected)
            legacy = max(paragraph_f1_score(selected, ref["evidence"]) for ref in gold[qid])
            records[method][qid] = {
                "question_id": qid,
                "selection_parseable": selection_was_parsed(responses[qid]["response"], prediction),
                "selected_chunks": len(selected), "predicted_paragraph_units": len(projected),
                "partial_paragraph_units": partial,
                "legacy_exact_text_f1": legacy,
                "paragraph_projected_f1": best_reference_f1(projected, gold_units[qid]),
            }
        if abs(mean(r["legacy_exact_text_f1"] for r in records[method].values()) - originals[method]) > 1e-12:
            raise ValueError(f"Legacy evidence score differs from the saved summary: {folder}")

    settings = {k: v for k, v in manifests["bm25"].items() if k != "method"}
    if any({k: v for k, v in manifests[m].items() if k != "method"} != settings for m in METHODS):
        raise ValueError("Run manifests differ beyond the retrieval method")
    common = {qid for qid in gold if all(records[m][qid]["selection_parseable"] for m in METHODS)}
    if not common:
        raise ValueError("No common questions with parseable evidence selections")
    metrics = {}
    for method in METHODS:
        rows = records[method]
        metrics[method] = {
            "questions": len(rows),
            "unparseable_selections": sum(not row["selection_parseable"] for row in rows.values()),
            "partial_paragraph_units": sum(row["partial_paragraph_units"] for row in rows.values()),
            "legacy_exact_text_f1_all": originals[method],
            "projected_f1_all_recorded_selections": mean(r["paragraph_projected_f1"] for r in rows.values()),
            "legacy_exact_text_f1_common": mean(rows[q]["legacy_exact_text_f1"] for q in common),
            "paragraph_projected_f1_common": mean(rows[q]["paragraph_projected_f1"] for q in common),
        }
    result = {
        "metric": "paragraph-projected set Evidence F1; best individual reference",
        "split": args.split,
        "prediction_policy": "All fully present source paragraphs in selected chunks; partial windows count as unmatched predicted units; never use gold labels to select predictions.",
        "gold_policy": "Whitespace/hyphen normalization; exact source paragraph, or unique in-document fragment of at least 20 characters. Unmatched annotations and figures/tables remain in the denominator.",
        "empty_policy": "Both prediction and reference empty yields 1, as in the original evaluator.",
        "common_question_count": len(common), "total_question_count": len(gold),
        "gold_annotation_mapping_counts_across_references": dict(mapping_counts),
        "raw_sha256": sha256(args.raw), "chunks_sha256": chunk_hash,
        "source_sha256": source_hashes, "methods": metrics,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for method in METHODS:
        with (args.output_dir / f"{method}_questions.jsonl").open("w", encoding="utf-8") as output:
            for qid in sorted(gold):
                output.write(json.dumps({**records[method][qid], "in_common_subset": qid in common}) + "\n")
    lines = ["# QASPER paragraph-projected evidence evaluation", "",
             f"Full {args.split} split: {len(gold)} questions. Common parseable subset: {len(common)} questions.", "",
             "| Method | Original exact text, all (%) | Projected, all* (%) | Exact text, common (%) | Projected, common (%) | Unparseable selections |",
             "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        m = metrics[method]
        lines.append(f"| {method} | {100*m['legacy_exact_text_f1_all']:.2f} | "
                     f"{100*m['projected_f1_all_recorded_selections']:.2f} | "
                     f"{100*m['legacy_exact_text_f1_common']:.2f} | "
                     f"{100*m['paragraph_projected_f1_common']:.2f} | {m['unparseable_selections']} |")
    lines += ["", "*All-question scores use the recorded evidence selections, including any valid selections retained from partially malformed responses. The common subset excludes a question for every method if any method had an unparseable selection.",
              "", result["prediction_policy"], "", result["gold_policy"], "", result["empty_policy"]]
    (args.output_dir / "evidence_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved audit to {args.output_dir}")


if __name__ == "__main__":
    main()
