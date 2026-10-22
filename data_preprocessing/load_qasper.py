"""
Download and save the official QASPER v0.3 dataset JSON files
This script only downloads and validates the raw dataset
"""

from __future__ import annotations

import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"

# Public QASPER v0.3 files
DATA_FILES = {
    "train": {
        "filename": "qasper-train-v0.3.json",
        "archive": "qasper-train-dev-v0.3.tgz",
        "url": (
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
            "qasper-train-dev-v0.3.tgz"
        ),
    },

    "dev": {
        "filename": "qasper-dev-v0.3.json",
        "archive": "qasper-train-dev-v0.3.tgz",
        "url": (
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
            "qasper-train-dev-v0.3.tgz"
        ),
    },

    "test": {
        "filename": "qasper-test-v0.3.json",
        "archive": "qasper-test-and-evaluator-v0.3.tgz",
        "url": (
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
            "qasper-test-and-evaluator-v0.3.tgz"
        ),
    }
}


def is_valid_json(path: Path) -> bool:
    """Return True if path contains a JSON object."""

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        return isinstance(data, dict) and bool(data)
    
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False


def download_archive(url: str, destination: Path, *, force: bool = False) -> Path:
    """Download a .tgz archive in chunks."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Proper destination
    if destination.exists() and not force:
        if tarfile.is_tarfile(destination):
            print(f"Archive already exists: {destination}")
            return destination

        print(f"Existing archive is invalid; downloading again: {destination}")

    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "QASPER-RAG-Data-Preparation/1.0"},
    )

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

        if not tarfile.is_tarfile(temporary):
            raise ValueError(f"Downloaded file is not a valid tar archive: {url}")

        temporary.replace(destination)
        print(
            f"Saved archive: {destination} "
            f"({destination.stat().st_size:,} bytes)"
        )
        return destination

    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def extract_json_from_archive(archive_path: Path, json_filename: str, destination: Path,) -> Path:
    """Extract and save one JSON file without unpacking the entire archive"""

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            matches = [
                member
                for member in archive.getmembers()
                if Path(member.name).name == json_filename
                and member.isfile()
            ]

            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Expected exactly one {json_filename!r} in "
                    f"{archive_path}; found {len(matches)}."
                )

            member = matches[0]
            extracted_file = archive.extractfile(member)

            if extracted_file is None:
                raise OSError(f"Could not read {member.name} from the archive.")

            with extracted_file:
                data = json.load(extracted_file)

        if not isinstance(data, dict) or not data:
            raise ValueError(f"Expected a non-empty JSON object in {json_filename}.")

        with temporary.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        temporary.replace(destination)
        print(f"Saved {destination} ({destination.stat().st_size:,} bytes)")

        return destination
    
    except Exception:
        if temporary.exists():
            temporary.unlink()

        raise


def validate_qasper_file(path: Path) -> dict[str, Any]:
    """Check the broad QASPER paper-record shape without modifying the data"""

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
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Ensure train, dev, and test JSON files exist and validate them

    Returns:
        (train_data, dev_data, test_data), each a mapping of paper key to paper record
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, dict[str, Any]] = {}
    downloaded_archives: dict[str, Path] = {}

    for split, metadata in DATA_FILES.items():
        destination = raw_dir / metadata["filename"]

        # Reuse an existing valid JSON file unless a forced refresh is requested
        if not force_download and is_valid_json(destination):
            print(f"JSON already exists and is valid: {destination}")
        else:
            url = metadata["url"]
            archive_path = raw_dir / metadata["archive"]

            # Train and dev share an archive, so download it only once per run
            if url not in downloaded_archives:
                downloaded_archives[url] = download_archive(
                    url,
                    archive_path,
                    force=force_download,
                )

            extract_json_from_archive(
                downloaded_archives[url],
                metadata["filename"],
                destination,
            )

        validate_qasper_file(destination)

        with destination.open("r", encoding="utf-8") as f:
            loaded[split] = json.load(f)

    return loaded["train"], loaded["dev"], loaded["test"]
