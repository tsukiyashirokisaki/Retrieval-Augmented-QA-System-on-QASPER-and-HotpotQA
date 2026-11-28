from sentence_transformers import CrossEncoder

class Reranker:
    # cross-encoder/ms-marco-MiniLM-L-6-v2:
    # Small, fast MS MARCO-trained cross-encoder
    # A standard baseline that adds little latency
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 device: str | None = None):
        self.model = CrossEncoder(model_name, device=device, max_length=512)

    def rerank(self, query: str, candidates: list[dict], texts: list[str], top_k: int) -> list[dict]:
        if not candidates:
            return candidates
        
        scores = self.model.predict([(query, t) for t in texts])
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        
        return [c for c, _ in ranked[:top_k]]