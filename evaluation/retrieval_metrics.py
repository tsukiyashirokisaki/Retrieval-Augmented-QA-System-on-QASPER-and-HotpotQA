"""Metrics for ground-truth sets of relevant chunk IDs."""


def _ids(results, k):
    return [r["chunk_id"] if isinstance(r, dict) else r for r in results[:k]]


def recall_at_k(results, relevant_ids, k: int) -> float:
    gold = set(relevant_ids)
    if not gold:
        return 0.0
    return len(set(_ids(results, k)) & gold) / len(gold)


def precision_at_k(results, relevant_ids, k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(_ids(results, k)) & set(relevant_ids)) / k


def reciprocal_rank(results, relevant_ids, k: int | None = None) -> float:
    gold = set(relevant_ids)
    if k is None:
        k = len(results)
    for rank, chunk_id in enumerate(_ids(results, k), 1):
        if chunk_id in gold:
            return 1.0 / rank
    return 0.0


def evaluate_queries(pipeline, questions: list[dict], method="bm25", k=5):
    """Questions: [{'question': str, 'relevant_chunk_ids': list,
                     'document_id': optional str}]."""
    scores = []
    for item in questions:
        gold = set(item["relevant_chunk_ids"])
        if not gold:  # Don't pretend unannotated examples are retrieval failures.
            continue
        results = pipeline.search(item["question"], top_k=k, method=method,
                                  document_id=item.get("document_id"))
        scores.append((recall_at_k(results, gold, k),
                       precision_at_k(results, gold, k),
                       reciprocal_rank(results, gold, k)))
    if not scores:
        raise ValueError("No questions with mapped relevant evidence")
    return {"queries": len(scores),
            "recall@k": sum(s[0] for s in scores) / len(scores),
            "precision@k": sum(s[1] for s in scores) / len(scores),
            "mrr@k": sum(s[2] for s in scores) / len(scores)}
