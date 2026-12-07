"""Build a validated, resumable QASPER embedding cache and pgvector collection."""
import hashlib
import json
from pathlib import Path

import numpy as np

from retrieval.dense import DenseRetriever
from retrieval.vector_db import PgVectorRetriever


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _validate(vectors, rows, dimension=None):
    if (vectors.ndim != 2 or vectors.shape[0] != rows or vectors.shape[1] < 1
            or (dimension is not None and vectors.shape[1] != dimension)
            or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0)):
        raise ValueError("Invalid checkpoint embedding shape, dimension, or values")


def build_batches(chunks, model, namespace, model_digest, checkpoint_dir, embed_fn, batch_size=16):
    """Return float32 embeddings, reusing only fully validated checkpoints."""
    if not chunks or not model_digest or batch_size < 1:
        raise ValueError("Chunks, model digest, and positive batch size are required")
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    text_hashes = [_digest(c["text"].encode("utf-8")) for c in chunks]
    identity = {"version": 1, "model": model, "namespace": namespace, "model_digest": model_digest,
                "ordered_text_hashes_sha256": _digest(json.dumps(text_hashes).encode("utf-8")),
                "chunks": len(chunks), "batch_size": batch_size}
    manifest = checkpoint_dir / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Checkpoint identity changed; choose a fresh checkpoint directory")
    else:
        if any(checkpoint_dir.glob("batch-*.npy")):
            raise ValueError("Checkpoint manifest missing; refusing to reuse existing batches")
        with manifest.open("x", encoding="utf-8") as out:
            json.dump(identity, out, indent=2)
    batches = []
    dimension = None
    total = (len(chunks) + batch_size - 1) // batch_size
    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        number = start // batch_size
        vector_file = checkpoint_dir / f"batch-{number:05d}.npy"
        metadata_file = vector_file.with_suffix(".json")
        if vector_file.exists() and metadata_file.exists():
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            vectors = np.load(vector_file, allow_pickle=False)
            if metadata != {"start": start, "end": end, "vectors_sha256": _digest(vectors.tobytes())}:
                raise ValueError(f"Invalid embedding checkpoint: {vector_file}")
        else:
            vectors = np.asarray(embed_fn([c["text"] for c in chunks[start:end]]), dtype=np.float32)
            _validate(vectors, end - start, dimension)
            tmp = vector_file.with_suffix(".npy.tmp")
            with tmp.open("wb") as stream:
                np.save(stream, vectors, allow_pickle=False)
            tmp.replace(vector_file)
            metadata = {"start": start, "end": end, "vectors_sha256": _digest(vectors.tobytes())}
            tmp_metadata = metadata_file.with_suffix(".json.tmp")
            tmp_metadata.write_text(json.dumps(metadata), encoding="utf-8")
            tmp_metadata.replace(metadata_file)
        _validate(vectors, end - start, dimension)
        dimension = vectors.shape[1]
        batches.append(vectors)
        print(f"Embedding batches: {number + 1}/{total} ({end}/{len(chunks)} chunks)", flush=True)
    return np.vstack(batches)


def index_split(chunks, split, model, cache_dir, checkpoint_dir, model_digest, embed_fn):
    namespace = f"qasper/{split}"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = DenseRetriever.cache_signature(model, namespace)
    vector_file = cache_dir / f"embeddings_{name}.npy"
    metadata_file = vector_file.with_suffix(".json")
    if not vector_file.exists() and not metadata_file.exists():
        vectors = build_batches(chunks, model, namespace, model_digest, checkpoint_dir, embed_fn)
        metadata = {"version": 2, "model": model, "namespace": namespace,
                    "text_sha256": [_digest(c["text"].encode("utf-8")) for c in chunks],
                    "vectors_sha256": _digest(vectors.tobytes())}
        vector_tmp = vector_file.with_suffix(".npy.tmp")
        with vector_tmp.open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        meta_tmp = metadata_file.with_suffix(".json.tmp")
        meta_tmp.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        vector_tmp.replace(vector_file)
        meta_tmp.replace(metadata_file)
    elif not vector_file.exists() or not metadata_file.exists():
        raise ValueError("Embedding cache is incomplete; investigate before resuming")
    # This loader verifies the cache and aligns vectors to chunk text hashes.
    dense = DenseRetriever(chunks, model=model, cache_dir=str(cache_dir), cache_namespace=namespace)
    table = PgVectorRetriever.index(chunks, dense.vectors, model, namespace)
    print(f"Indexed {len(chunks)} chunks in {table}", flush=True)
