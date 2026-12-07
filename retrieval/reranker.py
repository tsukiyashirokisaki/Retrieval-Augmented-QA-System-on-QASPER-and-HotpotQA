"""Cross-encoder reranking using the implementation from main."""

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def add_reranker_arguments(parser):
    parser.add_argument("--reranker-model", default=DEFAULT_MODEL)
    parser.add_argument("--reranker-device", default=None, help="cpu, cuda, or automatic selection")


def reranker_options(args):
    return {"reranker_model": args.reranker_model, "reranker_device": args.reranker_device}


class Reranker:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        from sentence_transformers import CrossEncoder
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
