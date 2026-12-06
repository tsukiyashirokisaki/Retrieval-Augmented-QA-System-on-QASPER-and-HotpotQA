from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import CrossEncoderReranker, DEFAULT_MODEL


class RetrievalPipeline:
    def __init__(self, chunks: list[dict],
                 embedding_model: str = "embeddinggemma:300m",
                 cache_dir: str | None = "artifacts/retrieval",
                 embed_fn=None, cache_namespace: str = "default",
                 rerank: bool = False,
                 reranker_model: str = DEFAULT_MODEL, reranker_device=None,
                 reranker_batch_size: int = 16, reranker_max_length: int = 512,
                 rerank_fn=None, dense_backend: str = "numpy",
                 vector_search: str = "exact", vector_ef_search: int = 100):
        if dense_backend not in ("numpy", "pgvector"):
            raise ValueError("dense_backend must be numpy or pgvector")
        if len({c["chunk_id"] for c in chunks}) != len(chunks):
            raise ValueError("Every chunk_id must be unique")
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks)
        self.dense = None
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir
        self.embed_fn = embed_fn
        self.cache_namespace = cache_namespace
        self.rerank = rerank
        self.reranker_model = reranker_model
        self.reranker = None
        self.reranker_options = (reranker_device, reranker_batch_size, reranker_max_length, rerank_fn)
        self.dense_backend = dense_backend
        self.vector_search, self.vector_ef_search = vector_search, vector_ef_search
        self._by_id = {c["chunk_id"]: c for c in chunks}

    def _get_dense(self) -> DenseRetriever:
        if self.dense is None:
            if self.dense_backend == "pgvector":
                from retrieval.vector_db import PgVectorRetriever
                self.dense = PgVectorRetriever(
                    self.chunks, model=self.embedding_model, cache_namespace=self.cache_namespace,
                    embed_fn=self.embed_fn, search_mode=self.vector_search,
                    ef_search=self.vector_ef_search)
                return self.dense
            self.dense = DenseRetriever(
                self.chunks, model=self.embedding_model,
                cache_dir=self.cache_dir, embed_fn=self.embed_fn,
                cache_namespace=self.cache_namespace)
        return self.dense

    def _get_reranker(self):
        if self.reranker is None:
            device, batch_size, max_length, score_fn = self.reranker_options
            self.reranker = CrossEncoderReranker(self.reranker_model, device, batch_size, max_length, score_fn)
        return self.reranker

    def close(self):
        if self.dense is not None and hasattr(self.dense, "close"):
            self.dense.close()

    def _retrieve(self, query: str, top_k: int, method: str,
                  document_id: str | None, candidate_k: int) -> list[dict]:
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

    def search(self, query: str, top_k: int = 5, method: str = "bm25",
               document_id: str | None = None, candidate_k: int = 20,
               rerank: bool | None = None) -> list[dict]:
        
        if method == "reranked":
            method, rerank = "hybrid", True
        rerank = self.rerank if rerank is None else rerank
        if not rerank:
            return self._retrieve(query, top_k, method, document_id, candidate_k)

        # Retrieve a wider candidate set, rerank it, keep top_k
        candidates = self._retrieve(query, max(top_k, candidate_k), method, document_id, candidate_k)
        
        return self._get_reranker().rerank(query, candidates, top_k)
