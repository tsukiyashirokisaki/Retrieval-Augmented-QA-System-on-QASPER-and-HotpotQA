"""
Checks whether the QASPER chunks are valid and ready to be used in the RAG system.
"""

import json
from pathlib import Path

path = Path("data/processed/train/chunks.jsonl")

with open(path, encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

print("Total chunks:", len(chunks))
print("\nFirst chunk:")

if chunks:
    print(json.dumps(chunks[0], indent=2, ensure_ascii=False))

print("\nUnique chunk IDs:", len({
    c["chunk_id"] for c in chunks
}))

print("Empty chunks:", sum(
    not c["text"].strip() for c in chunks
))

print("Chunks with evidence links:", sum(
    bool(c["gold_evidence_ids"]) for c in chunks
))
