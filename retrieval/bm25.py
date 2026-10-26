import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class BM25Retriever:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("Cannot index an empty chunk collection")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.term_freqs = [Counter(tokenize(c["text"])) for c in chunks]
        self.doc_lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avgdl = sum(self.doc_lengths) / len(chunks) or 1.0
        doc_freq = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        n = len(chunks)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def search(self, query: str, top_k: int = 5,
               document_id: str | None = None) -> list[dict]:
        if top_k <= 0:
            return []
        query_terms = set(tokenize(query))
        if not query_terms:
            return []
        results = []
        for chunk, tf, dl in zip(self.chunks, self.term_freqs, self.doc_lengths):
            if document_id is not None and chunk.get("document_id") != document_id:
                continue
            score = 0.0
            for term in query_terms:
                count = tf.get(term, 0)
                if count:
                    denom = count + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    score += self.idf[term] * count * (self.k1 + 1) / denom
            if score > 0:
                results.append({**chunk, "score": float(score)})
        results.sort(key=lambda r: (-r["score"], str(r["chunk_id"])))
        return [{**r, "rank": i} for i, r in enumerate(results[:top_k], 1)]
