
"""
Load preprocessed QASPER or HotpotQA data

Expected files under data/processed/<split>/:
    chunks.jsonl
    questions.jsonl
    evidence_chunk_map.jsonl
    preprocessing_report.json

PLEASE USE TO LOAD THE DATA LIKE THIS:
=====================================================

from load_processed_data import load_processed_split

data = load_processed_split("train", dataset="hotpot"/"qasper")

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

VALID_DATASETS = {"hotpot", "qasper"}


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
    dataset: str = "qasper",
    processed_dir: Path = PROCESSED_DIR,
) -> dict:
    """Load processed outputs for one dataset and split"""

    dataset = dataset.lower()

    if dataset not in VALID_DATASETS:
        raise ValueError(
            f"Unknown dataset {dataset!r}. "
            f"Choose one of: {', '.join(sorted(VALID_DATASETS))}"
        )

    folder = Path(processed_dir) / dataset / split

    chunks = load_jsonl(folder / f"chunks_{dataset}.jsonl")
    questions = load_jsonl(folder / f"questions_{dataset}.jsonl")
    evidence = load_jsonl(folder / f"evidence_chunk_map_{dataset}.jsonl")

    report_path = folder / f"preprocessing_report_{dataset}.json"

    if not report_path.exists():
        raise FileNotFoundError(f"File not found: {report_path}")

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    # Check that every chunk has an ID
    chunk_ids = [chunk.get("chunk_id") for chunk in chunks]

    if any(not chunk_id for chunk_id in chunk_ids):
        raise ValueError("Some chunks are missing chunk_id.")

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk_id values found.")

    chunk_id_set = set(chunk_ids)

    # Check that evidence mappings reference existing chunks
    for row in evidence:
        referenced_ids = (
            row.get("matched_chunk_ids", [])
            or row.get("evidence_chunk_ids", [])
        )

        for chunk_id in referenced_ids:
            if chunk_id not in chunk_id_set:
                raise ValueError(
                    f"Evidence references unknown chunk ID: {chunk_id}"
                )

    return {
        "dataset": dataset,
        "split": split,
        "chunks": chunks,
        "questions": questions,
        "evidence": evidence,
        "report": report,
    }
