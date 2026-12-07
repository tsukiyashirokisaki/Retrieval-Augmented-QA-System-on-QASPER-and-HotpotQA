import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Callable
from tqdm import tqdm
import numpy as np


class DenseRetriever:
    def __init__(self, chunks: list[dict], model: str = "embeddinggemma:300m",
                 batch_size: int = 16, cache_dir: str | None = None,
                 embed_fn: Callable[[list[str]], object] | None = None,
                 cache_namespace: str = "default"):
        if not chunks:
            raise ValueError("Cannot index an empty chunk collection")
        self.chunks, self.model = chunks, model
        self.batch_size = batch_size
        self.embed_fn = embed_fn or self._ollama_embed
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.cache_namespace = cache_namespace
        # Portable identity: no paths, machine information, chunk IDs/text/order.
        signature = self.cache_signature(model, cache_namespace)
        self.cache_file = None
        self.metadata_file = None
        if cache_dir is not None and embed_fn is None:
            folder = Path(cache_dir)
            folder.mkdir(parents=True, exist_ok=True)
            self.cache_file = folder / f"embeddings_{signature}.npy"
            self.metadata_file = self.cache_file.with_suffix(".json")
        if self.cache_file is not None and self.cache_file.exists():
            vectors = self._load_cache()
        else:
            # The old key proved exact model + ordered chunk identity. Adopt only
            # that exact cache; never guess the alignment of someone else's npy.
            legacy_signature = hashlib.sha256(json.dumps(
                [model, [(c["chunk_id"], c["text"]) for c in chunks]],
                ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
            legacy_file = (self.cache_file.parent / f"embeddings_{legacy_signature}.npy"
                           if self.cache_file is not None else None)
            if legacy_file is not None and legacy_file.exists():
                vectors = np.load(legacy_file, allow_pickle=False)
                self._validate_vectors(vectors)
                self._save_cache(vectors)
                self.vectors = self._normalize(vectors)
                return
            parts = []
            for start in tqdm(range(0, len(chunks), batch_size)):
                texts = [c["text"] for c in chunks[start:start + batch_size]]
                parts.append(np.asarray(self.embed_fn(texts), dtype=np.float32))
            vectors = np.vstack(parts)
            self._validate_vectors(vectors)
            if self.cache_file is not None:
                self._save_cache(vectors)
        self._validate_vectors(vectors)
        self.vectors = self._normalize(vectors)

    @staticmethod
    def cache_signature(model, namespace):
        """Same exact model tag and dataset/split produce the same portable key."""
        identity = {"version": 2, "model": model, "namespace": namespace}
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:20]

    def _text_hashes(self):
        # These validate the cache contents, but do not determine its filename.
        return [hashlib.sha256(c["text"].encode("utf-8")).hexdigest() for c in self.chunks]

    def _validate_vectors(self, vectors):
        if (vectors.ndim != 2 or vectors.shape[0] != len(self.chunks)
                or vectors.shape[1] == 0 or not np.isfinite(vectors).all()):
            raise ValueError("Embedding model/cache returned invalid vectors")

    def _save_cache(self, vectors):
        metadata = {"version": 2, "model": self.model, "namespace": self.cache_namespace,
                    "text_sha256": self._text_hashes(),
                    "vectors_sha256": hashlib.sha256(vectors.tobytes()).hexdigest()}
        vector_tmp = self.cache_file.with_suffix(".npy.tmp")
        metadata_tmp = self.metadata_file.with_suffix(".json.tmp")
        with vector_tmp.open("wb") as output:
            np.save(output, vectors, allow_pickle=False)
        metadata_tmp.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        vector_tmp.replace(self.cache_file)
        metadata_tmp.replace(self.metadata_file)

    def _load_cache(self):
        if not self.metadata_file.exists():
            raise ValueError(f"Cache metadata missing: {self.metadata_file}. Share the npy and json together, "
                             "or remove the incomplete cache and rebuild.")
        metadata = json.loads(self.metadata_file.read_text(encoding="utf-8"))
        if (metadata.get("version") != 2 or metadata.get("model") != self.model
                or metadata.get("namespace") != self.cache_namespace):
            raise ValueError("Embedding cache metadata does not match the requested model/dataset/split")
        cached_hashes, requested_hashes = metadata.get("text_sha256", []), self._text_hashes()
        if Counter(cached_hashes) != Counter(requested_hashes):
            raise ValueError(f"Chunks changed for cache {self.cache_file}. Use matching preprocessing outputs "
                             "or a fresh cache directory; do not rename embedding files.")
        vectors = np.load(self.cache_file, allow_pickle=False)
        self._validate_vectors(vectors)
        if hashlib.sha256(vectors.tobytes()).hexdigest() != metadata.get("vectors_sha256"):
            raise ValueError("Embedding npy and metadata checksum disagree; copy both from the same run")
        # Reordering chunks or changing IDs is safe: align rows by text, including duplicates.
        indices = defaultdict(deque)
        for index, key in enumerate(cached_hashes):
            indices[key].append(index)
        return vectors[[indices[key].popleft() for key in requested_hashes]]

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
