from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.fusion import reciprocal_rank_fusion


class RetrievalPipeline:
    def __init__(self, chunks: list[dict],
                 embedding_model: str = "qwen3-embedding:8b",
                 cache_dir: str | None = "artifacts/retrieval",
                 embed_fn=None, embedding_batch_size: int = 16):
        if len({c["chunk_id"] for c in chunks}) != len(chunks):
            raise ValueError("Every chunk_id must be unique")
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)
        self.dense = None
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir
        self.embed_fn = embed_fn
        self.embedding_batch_size = embedding_batch_size

    def _get_dense(self) -> DenseRetriever:
        if self.dense is None:
            self.dense = DenseRetriever(
                self.chunks, model=self.embedding_model,
                cache_dir=self.cache_dir, embed_fn=self.embed_fn,
                batch_size=self.embedding_batch_size)
        return self.dense

    def search(self, query: str, top_k: int = 5, method: str = "bm25",
               document_id: str | None = None, candidate_k: int = 20) -> list[dict]:
        if method == "bm25":
            return self.bm25.search(query, top_k, document_id)
        if method == "dense":
            return self._get_dense().search(query, top_k, document_id)
        if method == "hybrid":
            n = max(top_k, candidate_k)
            sparse = self.bm25.search(query, n, document_id)
            dense = self._get_dense().search(query, n, document_id)
            return reciprocal_rank_fusion([sparse, dense], top_k)
        raise ValueError("method must be 'bm25', 'dense', or 'hybrid'")
