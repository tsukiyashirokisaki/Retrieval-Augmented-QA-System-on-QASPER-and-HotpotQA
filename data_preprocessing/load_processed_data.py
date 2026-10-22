
"""
Load preprocessed QASPER data

Expected files under data/processed/<split>/:
    chunks.jsonl
    questions.jsonl
    evidence_chunk_map.jsonl
    preprocessing_report.json

PLEASE USE TO LOAD THE DATA LIKE THIS:
=====================================================

from load_processed_data import load_processed_split

data = load_processed_split("train")

chunks = data["chunks"]

# Text to embed and index in a vector database
texts = [chunk["text"] for chunk in chunks]

# IDs and metadata alongside the text
chunk_ids = [chunk["chunk_id"] for chunk in chunks]

=====================================================
"""

import json
from pathlib import Path

# Locate the processed data directory relative to this file
ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file into a list of dictionaries."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc

    return records


def load_processed_split(
    split: str,
    processed_dir: Path = PROCESSED_DIR,
) -> dict:
    """Load all processed outputs for one split"""

    folder = processed_dir / split

    chunks = load_jsonl(folder / "chunks.jsonl")
    questions = load_jsonl(folder / "questions.jsonl")
    evidence = load_jsonl(folder / "evidence_chunk_map.jsonl")

    report_path = folder / "preprocessing_report.json"
    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    # Check that every chunk has an ID
    chunk_ids = {chunk.get("chunk_id") for chunk in chunks}

    if None in chunk_ids:
        raise ValueError("Some chunks are missing chunk_id.")

    # Check that evidence mappings reference existing chunks
    for row in evidence:
        for chunk_id in row.get("matched_chunk_ids", []):
            if chunk_id not in chunk_ids:
                raise ValueError(
                    f"Evidence references unknown chunk ID: {chunk_id}"
                )

    return {
        "split": split,
        "chunks": chunks,
        "questions": questions,
        "evidence": evidence,
        "report": report,
    }


if __name__ == "__main__":
    for split_name in ("train", "validation", "test"):
        split_path = PROCESSED_DIR / split_name

        if not split_path.exists():
            print(f"Skipping {split_name}: output directory not found.")
            continue

        data = load_processed_split(split_name)

        print(f"\n{split_name.upper()}")
        print(f"Chunks:    {len(data['chunks'])}")
        print(f"Questions: {len(data['questions'])}")
        print(f"Evidence:  {len(data['evidence'])}")

    print("\nProcessed data loading check complete.")
