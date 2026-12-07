
import json
import csv
from pathlib import Path

ROOT_DIR = Path("artifacts/hotpot_validation_retrieval")
OUTPUT_DIR = Path("results/hotpot_validation_retrieval_csv")

CSV_COLUMNS = [
    "question_id",
    "question",
    "method",
    "latency_seconds",
    "recall@k",
    "precision@k",
    "mrr@k",
    "relevant_chunk_ids",
    "rank",
    "chunk_id",
    "doc_id",
    "title",
    "text",
    "score",
]


def process_folder(folder):
    jsonl_path = folder / "results.jsonl"

    if not jsonl_path.exists():
        print(f"Skipping {folder}: results.jsonl not found")
        return

    csv_path = OUTPUT_DIR / f"{folder.name}.csv"
    rows = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                result = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Invalid JSON in {jsonl_path}, line {line_number}: {e}")
                continue

            metrics = result.get("metrics") or {}
            hits = result.get("hits") or []

            base_row = {
                "question_id": result.get("question_id"),
                "question": result.get("question"),
                "method": result.get("method"),
                "latency_seconds": result.get("latency_seconds"),
                "recall@k": metrics.get("recall@k"),
                "precision@k": metrics.get("precision@k"),
                "mrr@k": metrics.get("mrr@k"),
                "relevant_chunk_ids": json.dumps(
                    result.get("relevant_chunk_ids", []),
                    ensure_ascii=False
                ),
            }

            if hits:
                for hit in hits:
                    row = base_row.copy()
                    row.update({
                        "rank": hit.get("rank"),
                        "chunk_id": hit.get("chunk_id"),
                        "doc_id": hit.get("doc_id"),
                        "title": hit.get("title"),
                        "text": hit.get("text"),
                        "score": hit.get("score"),
                    })
                    rows.append(row)
            else:
                rows.append(base_row)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Created {csv_path} ({len(rows)} rows)")


def main():
    if not ROOT_DIR.exists():
        print(f"Directory not found: {ROOT_DIR}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    folders = [p for p in ROOT_DIR.iterdir() if p.is_dir()]

    for folder in sorted(folders):
        process_folder(folder)

    print("\nConversion complete!")


if __name__ == "__main__":
    main()
