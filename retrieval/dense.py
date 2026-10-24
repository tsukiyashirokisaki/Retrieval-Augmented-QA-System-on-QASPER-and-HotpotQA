import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np


class DenseRetriever:
    def __init__(self, chunks: list[dict], model: str = "qwen3-embedding:8b",
                 batch_size: int = 16, cache_dir: str | None = None,
                 embed_fn: Callable[[list[str]], object] | None = None):
        if not chunks:
            raise ValueError("Cannot index an empty chunk collection")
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
            vectors = np.load(self.cache_file, allow_pickle=False)
        else:
            parts = []
            for start in range(0, len(chunks), batch_size):
                texts = [c["text"] for c in chunks[start:start + batch_size]]
                parts.append(np.asarray(self.embed_fn(texts), dtype=np.float32))
            vectors = np.vstack(parts)
            if self.cache_file is not None:
                np.save(self.cache_file, vectors)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedding model returned the wrong number of vectors")
        self.vectors = self._normalize(vectors)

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
