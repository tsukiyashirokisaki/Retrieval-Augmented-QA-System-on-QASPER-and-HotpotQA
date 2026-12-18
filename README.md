# Retrieval-Augmented QA System on QASPER and HotpotQA

A retrieval-augmented generation (RAG) pipeline for evidence-grounded question answering. It compares **BM25**, **dense**, **hybrid (reciprocal rank fusion)**, and **hybrid + cross-encoder reranking** retrieval on two benchmarks:

- **QASPER**: questions about NLP research papers, answered from the paper's own text.
- **HotpotQA**: multi-hop questions that need facts from more than one Wikipedia paragraph, with optional two-hop retrieval.

For every question, the system retrieves evidence chunks, asks a local LLM to answer from them, and scores both the answer and the evidence it cited.

> Built as a Georgia Tech CS6400 (Database Systems) course project. For the section-by-section map from the report to the code, and the full setup and experiment instructions, see **[docs/REPORT_GUIDE.md](docs/REPORT_GUIDE.md)**.

## Stack

| Part | Choice |
|---|---|
| Sparse retrieval | Okapi BM25, implemented from scratch |
| Dense retrieval | `embeddinggemma:300m` via Ollama; NumPy cache or PostgreSQL + **pgvector** (exact or HNSW search) |
| Fusion | Reciprocal rank fusion |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Answer model | `gemma4:e4b` via Ollama, temperature 0 |

## Results

**QASPER retrieval** (validation, 100 sampled questions, 82 with mapped evidence, top 5 chunks):

| Method | Recall@5 | Precision@5 | MRR@5 | Latency |
|---|---:|---:|---:|---:|
| BM25 | 51.2 | 13.9 | 38.7 | 1.9 ms |
| Dense | 63.9 | 17.3 | 49.0 | 27.4 ms |
| Hybrid | 61.7 | 16.8 | 43.6 | 38.5 ms |
| Hybrid + Reranker | **65.8** | **18.3** | **50.8** | 541.3 ms |

**QASPER end-to-end QA** (full test split, 1,451 questions):

| Method | Answer F1 | Evidence F1 (paragraph) |
|---|---:|---:|
| BM25 | 34.0 | 32.2 |
| Dense | **38.0** | **40.1** |
| Hybrid | 36.5 | 35.9 |
| Hybrid + Reranker | 37.6 | 38.7 |

**HotpotQA end-to-end QA** (validation, 100 questions, reranking on, two-hop retrieval):

| Method | Answer F1 | Supporting-fact F1 | Latency |
|---|---:|---:|---:|
| BM25 | 12.6 | 33.6 | 4.2 s |
| Dense | **14.6** | **37.2** | 2.9 s |
| Hybrid | 14.4 | 35.6 | 4.9 s |

All scores are percentages. Full tables, including every rerank and hop setting and the validation split, are in [`predictions/`](predictions/). The two benchmarks ran on different machines, so latencies can't be compared across them.

## Architecture

```mermaid
flowchart LR
    Data[QASPER / HotpotQA] --> Prep[Preprocess and chunk]
    Prep --> BM25[BM25]
    Prep --> Embed[Embeddings]
    Embed --> Dense[Dense search\nNumPy or pgvector]
    BM25 --> Fusion[Rank fusion]
    Dense --> Fusion
    Fusion --> Rerank[Optional reranker]
    Rerank --> Prompt[Prompt builder]
    Prompt --> LLM[Gemma via Ollama]
    LLM --> Eval[Answer and evidence evaluation]
```

A more detailed diagram is in the [report guide](docs/REPORT_GUIDE.md#architecture).

## Quickstart

Requires Python 3.11 and [Ollama](https://ollama.com/). Docker is only needed for the optional pgvector backend.

```sh
pip install -r requirements.txt
ollama pull embeddinggemma:300m
ollama pull gemma4:e4b

# Download and preprocess the datasets
python data_preprocessing/prepare_qasper.py
python data_preprocessing/prepare_hotpotqa.py

# Compare retrieval methods
python run_retrieval.py --dataset qasper --split validation --method all --limit 100

# End-to-end QA on a 100-question sample
python run_e2equery.py --dataset qasper --split validation --limit 100
```

To reproduce the reported experiments, see [docs/REPORT_GUIDE.md](docs/REPORT_GUIDE.md).

## Repository layout

| Path | Contents |
|---|---|
| `data_preprocessing/` | Dataset loaders, section parsing, chunking, evidence-to-chunk mapping |
| `retrieval/` | BM25, dense retrieval, rank fusion, reranker, pgvector backend |
| `query/` | Prompts, LLM calls, answer parsing, dataset evaluators |
| `evaluation/` | Retrieval metrics and paragraph-level evidence scoring |
| `scripts/` | Experiment and evaluation scripts |
| `predictions/`, `results/` | Reported result tables |
| `tests/` | Unit tests (`python -m unittest discover -s tests`) |

## Team

Po-Hsun Lin, Solomon Yan, Vijay Ramakrishnan

The QASPER and HotpotQA evaluators are adapted from the [QASPER baseline](https://github.com/allenai/qasper-led-baseline) and the [official HotpotQA repository](https://github.com/hotpotqa/hotpot). See the [report guide](docs/REPORT_GUIDE.md#contributions-and-reused-code) for the full list of reused code and AI assistance.
