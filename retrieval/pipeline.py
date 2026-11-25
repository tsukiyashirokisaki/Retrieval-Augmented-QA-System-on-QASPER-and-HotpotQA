from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import CrossEncoderReranker, DEFAULT_MODEL


class RetrievalPipeline:
    def __init__(self, chunks: list[dict],
                 embedding_model: str = "embeddinggemma:300m",
                 cache_dir: str | None = "artifacts/retrieval",
                 embed_fn=None, cache_namespace: str = "default",
                 reranker_model: str = DEFAULT_MODEL, reranker_device=None,
                 reranker_batch_size: int = 16, reranker_max_length: int = 512,
                 rerank_fn=None):
        if len({c["chunk_id"] for c in chunks}) != len(chunks):
            raise ValueError("Every chunk_id must be unique")
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)
        self.dense = None
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir
        self.embed_fn = embed_fn
        self.cache_namespace = cache_namespace
        self.reranker = CrossEncoderReranker(
            reranker_model, reranker_device, reranker_batch_size,
            reranker_max_length, score_fn=rerank_fn)

    def _get_reranker(self):
        return self.reranker.load()

    def _get_dense(self) -> DenseRetriever:
        if self.dense is None:
            self.dense = DenseRetriever(
                self.chunks, model=self.embedding_model,
                cache_dir=self.cache_dir, embed_fn=self.embed_fn,
                cache_namespace=self.cache_namespace)
        return self.dense

    def search(self, query: str, top_k: int = 5, method: str = "bm25",
               document_id: str | None = None, candidate_k: int = 20) -> list[dict]:
        if method == "bm25":
            return self.bm25.search(query, top_k, document_id)
        if method == "dense":
            return self._get_dense().search(query, top_k, document_id)
        if method in ("hybrid", "reranked"):
            n = max(top_k, candidate_k)
            sparse = self.bm25.search(query, n, document_id)
            dense = self._get_dense().search(query, n, document_id)
            fused = reciprocal_rank_fusion([sparse, dense], n if method == "reranked" else top_k)
            if method == "reranked":
                return self._get_reranker().rerank(query, fused, top_k)
            return fused
        raise ValueError("method must be 'bm25', 'dense', 'hybrid', or 'reranked'")
