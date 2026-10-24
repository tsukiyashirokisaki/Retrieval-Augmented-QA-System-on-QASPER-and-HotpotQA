from collections import defaultdict


def reciprocal_rank_fusion(rankings: list[list[dict]], top_k: int = 5,
                           rrf_k: int = 60) -> list[dict]:
    if rrf_k < 0:
        raise ValueError("rrf_k must be nonnegative")
    scores = defaultdict(float)
    chunks = {}
    for ranking in rankings:
        seen = set()
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] += 1 / (rrf_k + rank)
            chunks.setdefault(chunk_id, result)
    ordered = sorted(scores, key=lambda cid: (-scores[cid], str(cid)))
    return [{**chunks[cid], "score": scores[cid], "rank": rank}
            for rank, cid in enumerate(ordered[:max(top_k, 0)], start=1)]
