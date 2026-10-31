import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np


class DenseRetriever:
    def __init__(self, chunks: list[dict], model: str = "qwen3-embedding:8b",
                 batch_size: int = 16, cache_dir: str | None = None,
                 embed_fn: Callable[[list[str]], object] | None = None):
        if not chunks:
            raise ValueError("Cannot index an empty chunk collection")
        if batch_size < 1:
            raise ValueError("Embedding batch_size must be positive")
        self.chunks, self.model = chunks, model
        self.batch_size = batch_size
        self.embed_fn = embed_fn or self._ollama_embed
        signature = hashlib.sha256(json.dumps(
            [model, [(c["chunk_id"], c["text"]) for c in chunks]],
            ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
        self.cache_file = None
        if cache_dir is not None and embed_fn is None:
            folder = Path(cache_dir)
            folder.mkdir(parents=True, exist_ok=True)
            self.cache_file = folder / f"embeddings_{signature}.npy"
        if self.cache_file is not None and self.cache_file.exists():
            print(f"Loading cached embeddings: {self.cache_file}", flush=True)
            vectors = np.load(self.cache_file, allow_pickle=False)
        else:
            vectors = self._build_vectors()
            if self.cache_file is not None:
                self._atomic_save(self.cache_file, vectors)
                # The completed cache now contains every checkpointed batch.
                checkpoint_dir = self.cache_file.with_suffix(".parts")
                if checkpoint_dir.exists():
                    for path in checkpoint_dir.glob("*.npy"):
                        path.unlink()
                    if not any(checkpoint_dir.iterdir()):
                        checkpoint_dir.rmdir()
                print(f"Saved embeddings: {self.cache_file}", flush=True)
        self._validate(vectors, len(chunks))
        self.vectors = self._normalize(vectors)

    @staticmethod
    def _validate(vectors, rows, dimensions=None):
        if (vectors.ndim != 2 or vectors.shape[0] != rows or vectors.shape[1] == 0
                or (dimensions is not None and vectors.shape[1] != dimensions)
                or not np.isfinite(vectors).all()):
            raise ValueError("Invalid embedding shape or values; checkpoint was not advanced")

    @staticmethod
    def _atomic_save(path, vectors):
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as output:
            np.save(output, vectors, allow_pickle=False)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)

    def _build_vectors(self):
        parts, completed, dimensions = [], 0, None
        checkpoint_dir = self.cache_file.with_suffix(".parts") if self.cache_file else None
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(exist_ok=True)
            for path in sorted(checkpoint_dir.glob("*.npy")):
                start, end = map(int, path.stem.split("-"))
                if start != completed or end <= start or end > len(self.chunks):
                    raise ValueError(f"Non-contiguous embedding checkpoint: {path}")
                vectors = np.load(path, allow_pickle=False)
                self._validate(vectors, end - start, dimensions)
                dimensions = vectors.shape[1]
                parts.append(vectors)
                completed = end
        total = len(self.chunks)
        initial = completed
        started = perf_counter()
        print(f"Embedding {total:,} chunks | batch size {self.batch_size} | "
              f"resuming at {completed:,}/{total:,}", flush=True)
        if checkpoint_dir is not None:
            print(f"Checkpoint folder: {checkpoint_dir}", flush=True)
        while completed < total:
            end = min(completed + self.batch_size, total)
            print(f"Embedding chunks {completed + 1:,}-{end:,}...", flush=True)
            texts = [c["text"] for c in self.chunks[completed:end]]
            vectors = np.asarray(self.embed_fn(texts), dtype=np.float32)
            self._validate(vectors, end - completed, dimensions)
            dimensions = vectors.shape[1]
            if checkpoint_dir is not None:
                self._atomic_save(checkpoint_dir / f"{completed:09d}-{end:09d}.npy", vectors)
            parts.append(vectors)
            completed = end
            elapsed = perf_counter() - started
            rate = (completed - initial) / max(elapsed, 1e-9)
            eta = (total - completed) / rate
            print(f"Embedded {completed:,}/{total:,} ({completed / total:.1%}) | "
                  f"{rate:.2f} chunks/s | elapsed {elapsed / 60:.1f} min | "
                  f"ETA {eta / 60:.1f} min"
                  + (" | checkpoint saved" if checkpoint_dir is not None else ""), flush=True)
        return np.vstack(parts)

    def _ollama_embed(self, texts: list[str]):
        import ollama
        response = ollama.embed(model=self.model, input=texts)
        return response["embeddings"]

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def search(self, query: str, top_k: int = 5,
               document_id: str | None = None) -> list[dict]:
        if top_k <= 0 or not query.strip():
            return []
        query_vec = np.asarray(self.embed_fn([query]), dtype=np.float32)
        query_vec = self._normalize(query_vec)[0]
        scores = self.vectors @ query_vec
        candidates = [i for i, chunk in enumerate(self.chunks)
                      if document_id is None or chunk.get("document_id") == document_id]
        candidates.sort(key=lambda i: (-float(scores[i]), str(self.chunks[i]["chunk_id"])))
        return [{**self.chunks[i], "score": float(scores[i]), "rank": rank}
                for rank, i in enumerate(candidates[:top_k], 1)]
