"""
Download and save the official QASPER v0.3 dataset JSON files
This script only downloads and validates the raw dataset
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "qasper"

QASPER_REVISION = "91bc63e221475d59a6e17e4299fbfc5a919d7c7a"
QASPER_BASE_URL = (
    "https://huggingface.co/datasets/allenai/qasper/"
    f"resolve/{QASPER_REVISION}/qasper"
)

# Public QASPER v0.3 files
DATA_FILES = {
    "train": {
        "filename": "qasper-train-v0.3.json",
        "parquet": f"{QASPER_BASE_URL}/train-00000-of-00001.parquet",
    },
    "validation": {
        "filename": "qasper-validation-v0.3.json",
        "parquet": f"{QASPER_BASE_URL}/validation-00000-of-00001.parquet",
    },
    "test": {
        "filename": "qasper-test-v0.3.json",
        "parquet": f"{QASPER_BASE_URL}/test-00000-of-00001.parquet",
    },
}


def is_valid_json(path: Path) -> bool:
    """Return True if path contains a non-empty JSON object"""
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return isinstance(data, dict) and bool(data)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False


def save_json(data: dict[str, Any], destination: Path) -> None:
    """Write JSON atomically"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    try:
        with temporary.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def validate_qasper_file(path: Path) -> dict[str, Any]:
    """Check the broad QASPER paper-record shape without modifying the data"""

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path} must contain a non-empty JSON object.")

    sample_key, sample = next(iter(data.items()))
    if not isinstance(sample, dict):
        raise ValueError(f"Paper record {sample_key!r} is not an object.")

    field_counts = {
        "title": sum(isinstance(p, dict) and bool(p.get("title")) for p in data.values()),
        "abstract": sum(isinstance(p, dict) and bool(p.get("abstract")) for p in data.values()),
        "full_text": sum(isinstance(p, dict) and bool(p.get("full_text")) for p in data.values()),
        "qas": sum(isinstance(p, dict) and isinstance(p.get("qas"), (dict, list)) and bool(p.get("qas")) for p in data.values()),
        "figures_and_tables": sum(isinstance(p, dict) and "figures_and_tables" in p for p in data.values()),
    }

    print(f"\nValidated {path.name}")
    print(f"  Papers: {len(data):,}")
    print("  Records with fields:")
    for field, count in field_counts.items():
        print(f"    {field}: {count:,}/{len(data):,}")

    return {
        "path": str(path),
        "paper_count": len(data),
        "field_counts": field_counts,
        "sample_paper_key": sample_key,
        "sample_paper_id": sample.get("paper_id", sample_key),
    }


def load_qasper(
    raw_dir: Path | str = RAW_DIR,
    *,
    force_download: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Ensure train, validation, and test JSON files exist and validate them

    Returns:
        (train_data, validation_data, test_data), each a mapping of paper key to paper record
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    destinations = {
        split: raw_dir / metadata["filename"]
        for split, metadata in DATA_FILES.items()
    }

    # Reuse existing raw files when all are valid
    if not force_download and all(
        is_valid_json(path) for path in destinations.values()
    ):
        print("Using existing valid QASPER JSON files.")
        loaded = {}
        for split, path in destinations.items():
            validate_qasper_file(path)
            with path.open("r", encoding="utf-8") as f:
                loaded[split] = json.load(f)
        return loaded["train"], loaded["validation"], loaded["test"]

    data_files = {
        split: metadata["parquet"]
        for split, metadata in DATA_FILES.items()
    }

    dataset = load_dataset("parquet", data_files=data_files)

    loaded: dict[str, dict[str, Any]] = {}

    for split, metadata in DATA_FILES.items():
        records: dict[str, Any] = {}

        for item in dataset[split]:
            # Preserve the fields and nested structures supplied by Parquet
            record = dict(item)
            
            paper_id = record.get("paper_id") or record.get("id")

            if not paper_id:
                raise ValueError(
                    f"A record in the {split} split has no paper_id or id."
                )

            paper_id = str(paper_id)

            if paper_id in records:
                raise ValueError(
                    f"Duplicate paper ID {paper_id!r} in {split} split."
                )

            records[paper_id] = record

        if not records:
            raise ValueError(f"The {split} split contains no records.")

        destination = destinations[split]
        save_json(records, destination)
        validate_qasper_file(destination)
        loaded[split] = records

    return loaded["train"], loaded["validation"], loaded["test"]
