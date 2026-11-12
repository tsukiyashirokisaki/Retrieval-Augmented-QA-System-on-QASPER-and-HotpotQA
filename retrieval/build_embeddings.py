"""Build a full split's embedding cache without querying or generating answers.

python -m retrieval.build_embeddings --dataset qasper --split validation
"""
import argparse
from pathlib import Path

from data_preprocessing.load_processed_data import PROCESSED_DIR, load_jsonl
from retrieval.dense import DenseRetriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["qasper", "hotpot"])
    parser.add_argument("--split", required=True, choices=["train", "validation", "test"])
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/dataset_retrieval/embeddings"))
    parser.add_argument("--embedding-model", default="embeddinggemma:300m")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    folder = args.processed_dir / args.dataset / args.split
    if args.split == "validation" and not folder.is_dir():
        folder = args.processed_dir / args.dataset / "dev"
    try:
        chunks = load_jsonl(folder / f"chunks_{args.dataset}.jsonl")
    except FileNotFoundError as exc:
        parser.exit(1, f"{exc}\nPrepare or upload this split's chunks first.\n")
    print(f"Building {args.dataset}/{args.split}: {len(chunks):,} chunks | "
          f"model={args.embedding_model} | batch-size={args.batch_size}", flush=True)
    retriever = DenseRetriever(chunks, model=args.embedding_model, batch_size=args.batch_size,
                               cache_dir=str(args.cache_dir),
                               cache_namespace=f"{args.dataset}/{args.split}")
    print(f"Complete: {retriever.cache_file}\nMetadata: {retriever.metadata_file}", flush=True)


if __name__ == "__main__":
    main()
