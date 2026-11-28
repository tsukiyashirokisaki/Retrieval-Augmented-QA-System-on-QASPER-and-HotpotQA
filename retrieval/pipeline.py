from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.fusion import reciprocal_rank_fusion


class RetrievalPipeline:
    def __init__(self, chunks: list[dict],
                 embedding_model: str = "embeddinggemma:300m",
                 cache_dir: str | None = "artifacts/retrieval",
                 embed_fn=None, cache_namespace: str = "default",
                 rerank: bool = False,
                 reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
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
        self._by_id = {c["chunk_id"]: c for c in chunks}

    def _get_dense(self) -> DenseRetriever:
        if self.dense is None:
            self.dense = DenseRetriever(
                self.chunks, model=self.embedding_model,
                cache_dir=self.cache_dir, embed_fn=self.embed_fn,
                cache_namespace=self.cache_namespace)
        return self.dense

    def _get_reranker(self):
        if self.reranker is None:
            from retrieval.reranker import Reranker
            self.reranker = Reranker(self.reranker_model)
        return self.reranker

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
        
        rerank = self.rerank if rerank is None else rerank
        if not rerank:
            return self._retrieve(query, top_k, method, document_id, candidate_k)

        # Retrieve a wider candidate set, rerank it, keep top_k
        candidates = self._retrieve(query, max(top_k, candidate_k), method, document_id, candidate_k)
        
        texts = [c.get("text") or self._by_id[c["chunk_id"]]["text"] for c in candidates]
        
        return self._get_reranker().rerank(query, candidates, texts, top_k)