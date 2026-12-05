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
        ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)

        results = []
        for new_rank, (cand, score) in enumerate(ranked[:top_k], start=1):
            hit = dict(cand)
            hit["retrieval_score"] = cand.get("score")
            hit["retrieval_rank"] = cand.get("rank")
            hit["score"] = float(score)
            hit["rank"] = new_rank
            if "text" not in hit:
                hit["text"] = texts[candidates.index(cand)]
            results.append(hit)
        return results