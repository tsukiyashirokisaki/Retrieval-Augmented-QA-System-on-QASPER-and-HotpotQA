"""
Download HotpotQA splits from Hugging Face Parquet files and save them as JSON in the original HotpotQA record format
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "hotpot"

BASE_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa"
    "/resolve/main"
)

# Use the fullwiki training and test splits, and the distractor validation split
# The training split is divided into two shards
DATA_FILES = {
    "train": {
        "filename": "hotpot_train_v1.1.json",
        "files": [
            "fullwiki/train-00000-of-00002.parquet",
            "fullwiki/train-00001-of-00002.parquet",
        ],
    },
    "validation": {
        "filename": "hotpot_validation_distractor_v1.json",
        "files": [
            "distractor/validation-00000-of-00001.parquet",
        ],
    },
    "test": {
        "filename": "hotpot_test_fullwiki_v1.json",
        "files": [
            "fullwiki/test-00000-of-00001.parquet",
        ],
    },
}


def download_file(url: str, destination: Path) -> Path:
    """Download one file, reusing an existing non-empty file"""

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already downloaded: {destination.name}")
        return destination

    temporary = destination.with_suffix(destination.suffix + ".part")
    
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "HotpotQA-Data-Downloader/1.0"},
    )

    try:
        print(f"Downloading: {url}")

        with urllib.request.urlopen(request, timeout=120) as response:
            with temporary.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)

        if temporary.stat().st_size == 0:
            raise ValueError(f"Downloaded file is empty: {url}")

        temporary.replace(destination)
        print(f"Saved: {destination.name}")
        return destination

    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def convert_record(record: dict) -> dict:
    """Convert Hugging Face nested columns to original HotpotQA format"""

    context = record["context"]
    facts = record.get("supporting_facts")

    converted = dict(record)

    # Original HotpotQA context format:
    # [["Article title", ["sentence 1", "sentence 2"]], ...]
    if isinstance(context, dict):
        titles = context.get("title", [])
        sentences = context.get("sentences", [])
        converted["context"] = [
            [title, sentence_list]
            for title, sentence_list in zip(titles, sentences)
        ]

    # Original supporting_facts format:
    # [["Article title", sentence_index], ...]
    if isinstance(facts, dict):
        titles = facts.get("title", [])
        sentence_ids = facts.get("sent_id", [])
        converted["supporting_facts"] = [
            [title, sentence_id]
            for title, sentence_id in zip(titles, sentence_ids)
        ]

    # The original dataset uses _id. Hugging Face uses id
    if "id" in converted:
        converted["_id"] = converted.pop("id")

    return converted


def download_split(name: str, metadata: dict) -> Path:
    """Download Parquet shards and save a validated JSON list"""

    parquet_dir = RAW_DIR / "parquet" / name
    output_path = RAW_DIR / metadata["filename"]
    temporary_json = output_path.with_suffix(".json.part")

    if output_path.exists() and output_path.stat().st_size > 0:
        try:
            with output_path.open("r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, list) and existing:
                print(f"JSON already exists: {output_path}")
                return output_path
        except (OSError, json.JSONDecodeError):
            pass

    records = []

    for relative_path in metadata["files"]:
        parquet_path = download_file(
            f"{BASE_URL}/{relative_path}?download=true",
            parquet_dir / Path(relative_path).name,
        )

        table = pq.read_table(parquet_path)
        records.extend(
            convert_record(record)
            for record in table.to_pylist()
        )

    if not records:
        raise ValueError(f"No records found for split: {name}")

    for index, record in enumerate(records):
        if not isinstance(record.get("question"), str):
            raise ValueError(f"Invalid question in {name}, record {index}")
        
        if not isinstance(record.get("context"), list):
            raise ValueError(f"Invalid context in {name}, record {index}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with temporary_json.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)

        # Verify JSON can be read before replacing the final file
        with temporary_json.open("r", encoding="utf-8") as f:
            check = json.load(f)

        if len(check) != len(records):
            raise ValueError("JSON verification failed.")

        temporary_json.replace(output_path)

    finally:
        temporary_json.unlink(missing_ok=True)

    print(f"Saved {output_path}")
    print(f"Records: {len(records):,}")
    print(f"Size: {output_path.stat().st_size:,} bytes")

    return output_path


def load_hotpotqa():
    """Download all configured splits and return train, validation, test lists"""

    loaded = {}

    for name, metadata in DATA_FILES.items():
        path = download_split(name, metadata)
        with path.open("r", encoding="utf-8") as f:
            loaded[name] = json.load(f)

    return loaded["train"], loaded["validation"], loaded["test"]
