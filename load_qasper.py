"""
Download and save the official QASPER v0.3 dataset JSON files.
This script only downloads and validates the raw dataset.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"

# Public QASPER v0.3 files
DATA_FILES = {
    "train": {
        "filename": "qasper-train-v0.3.json",
        "url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    },

    "dev": {
        "filename": "qasper-dev-v0.3.json",
        "url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    },

    "test": {
        "filename": "qasper-test-v0.3.json",
        "url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
    }
}


def download_file(url: str, destination: Path, *, force: bool = False) -> Path:
    """Download a file if it is missing; validate JSON before accepting it."""

    destination.parent.mkdir(parents=True, exist_ok=True)

    # Proper destination
    if destination.exists() and not force:
        try:
            with destination.open("r", encoding="utf-8") as f:
                json.load(f)
                
            print(f"Already exists and is valid: {destination}")
            return destination
        
        except (json.JSONDecodeError, UnicodeDecodeError):
            print(f"Existing file is invalid JSON; downloading again: {destination}")

    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "QASPER-RAG-Data-Preparation/1.0"})

    # Download the files
    print(f"Downloading {url}")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with temporary.open("wb") as f:
                while True:
                    block = response.read(1024 * 1024) # 1MB at a time
                    if not block:
                        break
                    f.write(block)

        # Ensure the downloaded response is JSON, not an HTML error page.
        with temporary.open("r", encoding="utf-8") as f:
            parsed = json.load(f)

        if not isinstance(parsed, dict):
            raise ValueError(f"Expected a JSON object at top level: {url}")

        temporary.replace(destination)
        print(f"Saved {destination} ({destination.stat().st_size:,} bytes)")

        return destination
    
    except Exception:
        if temporary.exists():
            temporary.unlink()

        raise


def validate_qasper_file(path: Path) -> dict[str, Any]:
    """Check the broad QASPER paper-record shape without modifying the data."""

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"{path} should contain a top-level JSON object.")

    if not data:
        raise ValueError(f"{path} contains no paper records.")

    sample_key, sample = next(iter(data.items()))
    if not isinstance(sample, dict):
        raise ValueError(f"Paper record {sample_key!r} is not a JSON object.")

    # Report schema features rather than requiring every optional field to exist.
    field_counts = {
        "title": sum(isinstance(p, dict) and bool(p.get("title")) for p in data.values()),
        "abstract": sum(isinstance(p, dict) and bool(p.get("abstract")) for p in data.values()),
        "full_text": sum(isinstance(p, dict) and bool(p.get("full_text")) for p in data.values()),
        "qas": sum(isinstance(p, dict) and isinstance(p.get("qas"), list) for p in data.values()),
        "figures_and_tables": sum(
            isinstance(p, dict) and "figures_and_tables" in p for p in data.values()
        ),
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
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Ensure train/dev files exist, validate them, and return both datasets.

    Returns:
        (train_data, dev_data), each a mapping of paper key to paper record.
    """

    raw_dir = Path(raw_dir)
    loaded: dict[str, dict[str, Any]] = {}

    for split, metadata in DATA_FILES.items():
        destination = raw_dir / metadata["filename"]

        download_file(metadata["url"], destination, force=force_download)
        validate_qasper_file(destination)

        with destination.open("r", encoding="utf-8") as f:
            loaded[split] = json.load(f)

    return loaded["train"], loaded["dev"], loaded["test"]
