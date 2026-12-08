# QASPER local retrieval after full-chunk prompt change

100 validation questions, 82 with mapped evidence; seed 42; top 5; candidate 20; exact pgvector search. All 100 contribute to latency. Reranker runs on CPU. The change affects QA prompts, not retrieval.

| Method | Recall@5 (%) | Precision@5 (%) | MRR@5 (%) | Mean latency (ms) |
|---|---:|---:|---:|---:|
| bm25 | 51.24 | 13.90 | 38.70 | 1.89 |
| dense | 63.92 | 17.32 | 49.02 | 27.39 |
| hybrid | 61.65 | 16.83 | 43.58 | 38.48 |
| reranked | 65.79 | 18.29 | 50.77 | 541.34 |
