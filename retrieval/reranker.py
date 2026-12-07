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

        scores = self.model.predict([(query, text) for text in texts])
        ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
        return [candidate for candidate, _ in ranked[:top_k]]
