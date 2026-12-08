# QASPER local validation retrieval

100 questions sampled with seed 42; 82 scored for quality and 18 lacked mapped evidence. All 100 contribute to mean latency. Top-k 5; candidate-k 20; exact pgvector search. Cross-encoder ran on CPU. Latency excludes setup and warmups.

| Method | Recall@5 (%) | Precision@5 (%) | MRR@5 (%) | Mean latency (ms) |
|---|---:|---:|---:|---:|
| bm25 | 51.24 | 13.90 | 38.70 | 1.46 |
| dense | 63.92 | 17.32 | 49.02 | 216.36 |
| hybrid | 61.65 | 16.83 | 43.58 | 26.31 |
| reranked | 65.79 | 18.29 | 50.77 | 534.99 |
