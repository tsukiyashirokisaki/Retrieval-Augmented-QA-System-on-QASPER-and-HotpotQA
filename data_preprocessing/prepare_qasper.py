"""
Prepare QASPER JSON files for RAG indexing

Expected inputs:
  data/raw/qasper-train-v0.3.json
  data/raw/qasper-validation-v0.3.json
  data/raw/qasper-test-v0.3.json

Outputs (per split):
  data/processed/<split>/chunks.jsonl
  data/processed/<split>/questions.jsonl
  data/processed/<split>/evidence_chunk_map.jsonl
  data/processed/<split>/preprocessing_report.json

Notes:
- Uses paragraph-aware chunks. Normal paragraphs are packed together up to the target.
- Oversized paragraphs are split into overlapping token windows; every window keeps the same source paragraph index so provenance remains traceable.
- Handles QASPER answer annotations in both the official nested shape {"annotation_id": ..., "answer": {...}} and a flatter shape.
- Evidence is mapped conservatively: exact normalized paragraph matches are preferred.
- Evidence that cannot be matched (including figure/table references) is retained in the question/evidence records and counted in the report rather than discarded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from load_qasper import load_qasper

from section_parser import parse_sections
from chunking import build_chunks
from io_utils import write_jsonl
from text_utils import normalize_text
from qasper_annotations import parse_questions, map_evidence
from config import TARGET_TOKENS, MAX_TOKENS, OVERLAP_TOKENS, TOKENIZER_NAME

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "qasper"
OUT_DIR = ROOT / "data" / "processed" / "qasper"

TRAIN_FILE = RAW_DIR / "qasper-train-v0.3.json"
VALIDATION_FILE = RAW_DIR / "qasper-validation-v0.3.json"
TEST_FILE = RAW_DIR / "qasper-test-v0.3.json"


def prepare_split( split_name: str, papers: dict[str, Any], tokenizer) -> dict[str, Any]:
    chunks_out: list[dict[str, Any]] = []
    questions_out: list[dict[str, Any]] = []
    evidence_out: list[dict[str, Any]] = []
    docs_seen = 0
    missing_full_text = 0
    evidence_total = 0
    evidence_matched = 0
    total_sections = 0

    for paper_key, paper in papers.items():
        if not isinstance(paper, dict):
            continue

        docs_seen += 1
        doc_id = normalize_text(paper.get("paper_id") or paper.get("id") or paper_key)
        title = normalize_text(paper.get("title"))
        abstract = normalize_text(paper.get("abstract"))
        full_text = paper.get("full_text")
        sections = parse_sections(full_text)

        if not sections:
            missing_full_text += 1
        total_sections += len(sections)

        # Chunks
        chunks, paragraph_to_chunks = build_chunks(tokenizer, doc_id, title, abstract, sections)
        chunks_out.extend(chunks)

        # Questions
        questions = parse_questions(paper, doc_id)
        questions_out.extend(questions)

        # Evidence
        evidence_rows, n_ev, n_matched = map_evidence(questions, doc_id, paragraph_to_chunks)
        evidence_out.extend(evidence_rows)
        evidence_total += n_ev
        evidence_matched += n_matched

    out_split = OUT_DIR / split_name
    n_chunks = write_jsonl(out_split / "chunks_qasper.jsonl", chunks_out)
    n_questions = write_jsonl(out_split / "questions_qasper.jsonl", questions_out)
    n_evidence = write_jsonl(out_split / "evidence_chunk_map_qasper.jsonl", evidence_out)

    report = {
        "split": split_name,
        "source": "QASPER v0.3 (loaded by load_qasper.py)",
        "documents": docs_seen,
        
        "sections": total_sections,
        "chunks": n_chunks,
        "questions": n_questions,

        "evidence_records": n_evidence,
        "evidence_text_items": evidence_total,
        "evidence_items_matched": evidence_matched,
        "evidence_match_rate": round(evidence_matched / evidence_total, 4) if evidence_total else None,

        "documents_without_parsed_full_text": missing_full_text,
        
        "tokenizer": TOKENIZER_NAME,
        "target_tokens": TARGET_TOKENS,
        "max_tokens": MAX_TOKENS,
        "overlap_tokens_for_long_paragraphs": OVERLAP_TOKENS,

        "notes": [
            "Evidence mapping is heuristic; review unmatched evidence before using it as a gold retrieval label.",
            "Figure/table evidence may remain unmatched because this script does not index figures_and_tables.",
            "Chunk token counts use the selected tokenizer without special tokens.",
        ],
    }

    out_split.mkdir(parents=True, exist_ok=True)

    with (out_split / "preprocessing_report_qasper.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def main() -> None:
    print(f"Loading tokenizer: {TOKENIZER_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    train_data, validation_data, test_data = load_qasper()

    datasets = [
        ("train", train_data),
        ("validation", validation_data),
        ("test", test_data)
    ]

    for split_name, papers in datasets:
        print(f"\nPreparing {split_name}: {len(papers)} papers")

        report = prepare_split(split_name, papers, tokenizer)

        print(json.dumps(report, indent=2, ensure_ascii=False))

    print("\nFinished. Outputs are under data/processed/qasper.")


if __name__ == "__main__":
    main()
