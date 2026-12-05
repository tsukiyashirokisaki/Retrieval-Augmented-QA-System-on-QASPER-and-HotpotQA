"""
Prepare HotpotQA using chunking utilities
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
import time

from transformers import AutoTokenizer

from config import TOKENIZER_NAME
from chunking import build_chunks
from text_utils import normalize_text, normalize_for_match
from io_utils import write_jsonl
from load_hotpotqa import load_hotpotqa
from hotpotqa_annotations import parse_hotpot_questions, map_hotpot_supporting_facts

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "processed" / "hotpot"


def stable_section_id(title):
    slug = (
        re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48]
        or "section"
    )
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{digest}"


def records_to_sections(records):
    """Deduplicate context titles and retain sentences as separate paragraphs"""

    by_normalized_title = {}
    display_titles = {}

    for record in records:
        for title, sentences in record.get("context", []):
            title = str(title)
            key = normalize_for_match(title)

            if not key:
                continue

            if key not in by_normalized_title:
                by_normalized_title[key] = []
                display_titles[key] = title

            seen = {
                normalize_for_match(sentence)
                for sentence in by_normalized_title[key]
            }

            for sentence in sentences:
                sentence = normalize_text(sentence)
                normalized_sentence = normalize_for_match(sentence)

                if sentence and normalized_sentence not in seen:
                    by_normalized_title[key].append(sentence)
                    seen.add(normalized_sentence)

    sections = []
    title_to_section_id = {}

    for index, (key, sentences) in enumerate(
        by_normalized_title.items()
    ):
        title = display_titles[key]
        section_id = stable_section_id(title)

        title_to_section_id[title] = section_id

        sections.append({
            "section_id": section_id,
            "section_name": title,
            "section_index": index,
            "paragraphs": sentences,
        })

    return sections, title_to_section_id


def prepare_split(split_name, records, tokenizer):
    """Create chunks, questions, evidence mappings, and a report."""

    split_dir = OUT_DIR / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    sections, title_to_section_id = records_to_sections(records)

    chunks = []
    paragraph_to_chunks = {}

    # One document per context title
    # Each source sentence is retained as a separate paragraph to preserve sentence-level provenance
    start_time = time.time()
    total_sections = len(sections)

    for i, section in enumerate(sections, start=1):
        section_chunks, mapping = build_chunks(
            tokenizer=tokenizer,
            doc_id=section["section_id"],
            title=section["section_name"],
            abstract="",
            sections=[section],
        )

        chunks.extend(section_chunks)
        paragraph_to_chunks.update(mapping)

        # Time just to see progress
        if i % 100 == 0 or i == total_sections:
            elapsed = time.time() - start_time
            rate = i / elapsed if elapsed else 0
            remaining = (
                (total_sections - i) / rate if rate else 0
            )

            print(
                f"[{split_name}] sections={i:,}/{total_sections:,} "
                f"chunks={len(chunks):,} "
                f"elapsed={elapsed / 60:.1f} min "
                f"ETA={remaining / 60:.1f} min",
                flush=True,
            )

    questions = parse_hotpot_questions(records)

    evidence_rows, evidence_report = map_hotpot_supporting_facts(
        records,
        paragraph_to_chunks,
        title_to_section_id,
    )

    write_jsonl(split_dir / "chunks_hotpot.jsonl", chunks)
    write_jsonl(split_dir / "questions_hotpot.jsonl", questions)
    write_jsonl(
        split_dir / "evidence_chunk_map_hotpot.jsonl",
        evidence_rows,
    )

    actual_ids = {
        str(chunk.get("chunk_id", chunk.get("id", "")))
        for chunk in chunks
    }

    referenced_ids = {
        str(chunk_id)
        for row in evidence_rows
        for chunk_id in row.get("evidence_chunk_ids", [])
    }

    report = {
        "dataset": "hotpotqa",
        "split": split_name,
        "records": len(records),
        "unique_context_titles": len(sections),
        "chunks": len(chunks),
        "questions": len(questions),
        "questions_with_mapped_evidence": sum(
            bool(row.get("evidence_chunk_ids"))
            for row in evidence_rows
        ),
        "questions_with_unmapped_evidence": sum(
            bool(row.get("unmapped_supporting_facts"))
            for row in evidence_rows
        ),
        "chunk_ids_referenced_but_missing": sorted(
            referenced_ids - actual_ids
        ),
        **evidence_report,
        "notes": [
            "Supporting facts use zero-based sentence indices.",
            "Context titles are deduplicated within each split.",
            "Test records may omit gold answers and supporting facts.",
            "Evidence mapping depends on the source sentence indices "
            "remaining aligned with the original context.",
        ],
    }

    report_path = split_dir / "preprocessing_report_hotpot.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    mapped = evidence_report.get("supporting_facts_mapped", 0)
    total = evidence_report.get("supporting_facts_total", 0)

    print(
        f"[{split_name}] "
        f"records={len(records):,} "
        f"chunks={len(chunks):,} "
        f"questions={len(questions):,} "
        f"mapped supporting facts={mapped:,}/{total:,}"
    )

    if report["chunk_ids_referenced_but_missing"]:
        print(
            f"WARNING [{split_name}]: some evidence chunk IDs "
            "are absent from chunks.jsonl"
        )

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "validation", "test"],
        default=["train", "validation"],
        help="Which dataset splits to preprocess.",
    )

    args = parser.parse_args()

    # The updated loader downloads/caches the files and returns a tuple.
    train_records, validation_records, test_records = load_hotpotqa()

    # FOR TESTING PURPOSES - REMOVE AFTER
    #train_records = train_records[:100]
    #validation_records = validation_records[:100]

    datasets = {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    for split_name in args.splits:
        records = datasets[split_name]
        print(f"\nPreparing {split_name}: {len(records):,} records", flush=True)

        report = prepare_split(split_name, records, tokenizer)

        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        
    print("\nFinished. Outputs are under data/processed/hotpot.")

if __name__ == "__main__":
    main()
