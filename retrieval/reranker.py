"""Batched query/passage cross-encoder scoring, loaded only when requested."""
import math

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def add_reranker_arguments(parser):
    parser.add_argument("--reranker-model", default=DEFAULT_MODEL)
    parser.add_argument("--reranker-device", default=None, help="cpu, cuda, or automatic selection")
    parser.add_argument("--reranker-batch-size", type=int, default=16)
    parser.add_argument("--reranker-max-length", type=int, default=512,
                        help="Maximum combined query/passage tokens")


def reranker_options(args):
    return {"reranker_model": args.reranker_model, "reranker_device": args.reranker_device,
            "reranker_batch_size": args.reranker_batch_size,
            "reranker_max_length": args.reranker_max_length}


class CrossEncoderReranker:
    def __init__(self, model=DEFAULT_MODEL, device=None, batch_size=16,
                 max_length=512, score_fn=None):
        if batch_size < 1 or max_length < 1:
            raise ValueError("Reranker batch size and maximum length must be positive")
        self.model_name, self.device = model, device
        self.batch_size, self.max_length = batch_size, max_length
        self.score_fn = score_fn
        self.model = None

    def load(self):
        if self.model is None and self.score_fn is None:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name, device=self.device,
                                      max_length=self.max_length)
        return self

    def rerank(self, query, candidates, top_k=5):
        if top_k < 1 or not candidates:
            return []
        pairs = [(query, hit["text"]) for hit in candidates]
        self.load()
        scores = (self.score_fn(pairs) if self.score_fn is not None else
                  self.model.predict(pairs, batch_size=self.batch_size,
                                     show_progress_bar=False))
        scores = [float(score) for score in scores]
        if len(scores) != len(candidates) or not all(math.isfinite(s) for s in scores):
            raise ValueError("Reranker must return one finite score per candidate")
        # Stable sorting preserves the fused order for tied scores.
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [{**candidates[i], "retrieval_score": candidates[i]["score"],
                 "retrieval_rank": candidates[i]["rank"],
                 "score": scores[i], "rank": rank}
                for rank, i in enumerate(order, 1)]
