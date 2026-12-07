"""Import a validated embedding cache into PostgreSQL without re-embedding it."""
import argparse
import hashlib
import json
from pathlib import Path

from data_preprocessing.load_processed_data import PROCESSED_DIR, load_jsonl
from retrieval.dense import DenseRetriever
from retrieval.vector_db import PgVectorRetriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["qasper", "hotpot"])
    parser.add_argument("--split", required=True, choices=["train", "validation", "test"])
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/dataset_retrieval/embeddings"))
    parser.add_argument("--embedding-model", default="embeddinggemma:300m")
    parser.add_argument("--hnsw", action="store_true", help="Build an approximate cosine index")
    args = parser.parse_args()
    folder = args.processed_dir / args.dataset / args.split
    if args.split == "validation" and not folder.is_dir():
        folder = args.processed_dir / args.dataset / "dev"
    chunks = [{**c, "document_id": c["doc_id"]}
              for c in load_jsonl(folder / f"chunks_{args.dataset}.jsonl")]
    namespace = f"{args.dataset}/{args.split}"
    signature = DenseRetriever.cache_signature(args.embedding_model, namespace)
    legacy = hashlib.sha256(json.dumps([args.embedding_model,
        [(c["chunk_id"], c["text"]) for c in chunks]], ensure_ascii=False).encode()).hexdigest()[:20]
    if not any((args.cache_dir / f"embeddings_{key}.npy").exists() for key in (signature, legacy)):
        parser.error("No matching embedding cache. Build embeddings first or specify --cache-dir.")
    # Existing loader validates model, text alignment and npy checksum, including legacy migration.
    dense = DenseRetriever(chunks, model=args.embedding_model, cache_dir=str(args.cache_dir),
                           cache_namespace=namespace)
    table = PgVectorRetriever.index(chunks, dense.vectors, args.embedding_model, namespace, args.hnsw)
    print(f"Indexed {len(chunks):,} chunks: {table}")


if __name__ == "__main__":
    main()
