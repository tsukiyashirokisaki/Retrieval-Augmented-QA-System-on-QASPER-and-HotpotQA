# QASPER validation experiment on PACE

This experiment compares BM25, dense, hybrid RRF, and hybrid RRF followed by a cross-encoder. It uses the existing paragraph-aware corpus, the same seeded 100-question retrieval sample as the milestone, and the full 1,005-question validation split for QA. QA prompts include the full text of every retrieved chunk, unlike the milestone's 250-character excerpts. Both tables use percentages for quality scores.

The database is a backend for dense retrieval; BM25 remains in memory. All QASPER searches are restricted to the question's paper, and pgvector uses exact cosine search for such queries, even if HNSW was requested. The quality comparison isolates the reranker; it does **not** establish a database speedup against NumPy. For a database speed comparison, run a separate matched experiment on the same node with `--dense-backend numpy`, and compare measured latency and setup costs.

## Prerequisites

- Transfer this code and matching processed and raw QASPER validation data to PACE. Use the same preparation outputs as the milestone. The runners accept the `dev` directory and `qasper-dev-v0.3.json` as validation inputs.
- Install the updated `requirements.txt` in `.venv-pace`, including `psycopg[binary]`.
- Make the existing `embeddinggemma:300m` validation cache available under `$HOME/scratch/cs6400-embedding-cache`, or set `CACHE_DIR`. The cache is checked against the model and corpus before import. The cache contains corpus embeddings; query embeddings still require Ollama.
- Make `embeddinggemma:300m`, `gemma4:e4b`, and the cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` available to the compute node. Cache the cross-encoder in advance if the node cannot download from Hugging Face, or set `RERANKER_MODEL` to its local model path.
- Install PostgreSQL and pgvector in `$HOME/scratch/qasper-pg` (or set `PG_BIN` to their `bin` directory). Each Slurm job starts its own database on a private Unix socket in a temporary directory on the compute node, imports the validation embeddings, and stops the server on exit. The database is rebuilt per job and cannot be shared across them. Database import time is outside the reported per-query retrieval latency.
- Ensure the project directory, embedding cache and installed PostgreSQL are accessible to the allocated compute node. `mkdir -p logs` is required **before** submitting because Slurm opens its output path before the script starts.

## Run

From the PACE project directory, optionally set `RUN_DIR`, `CACHE_DIR`, `OLLAMA_EXECUTABLE`, `PG_BIN`, `EMBEDDING_MODEL`, `MODEL`, and `RERANKER_MODEL` in your shell. Use the same values for each job; the default result directory is `results/qasper_validation_pgvector_reranker`. The script sets the database connection for each job automatically.

```bash
mkdir -p logs
sbatch --export=ALL,STAGE=retrieval scripts/qasper_pace.sbatch
sbatch --export=ALL,STAGE=reranked scripts/qasper_pace.sbatch
```

Run each full-split QA configuration. Use separate jobs and respect PACE's allocation and scheduling rules:

```bash
sbatch --export=ALL,STAGE=qa,METHOD=bm25 scripts/qasper_pace.sbatch
sbatch --export=ALL,STAGE=qa,METHOD=dense scripts/qasper_pace.sbatch
sbatch --export=ALL,STAGE=qa,METHOD=hybrid scripts/qasper_pace.sbatch
sbatch --export=ALL,STAGE=qa,METHOD=reranked scripts/qasper_pace.sbatch
```

The sample and method settings are identical across runs. Each job indexes the cached embeddings again, including after a QA resubmission. End-to-end predictions are checkpointed and can be resumed by resubmitting the same job with the same settings and output directory; the manifest rejects changed settings or source code. Use a fresh output directory for runs with full chunks if the previous run used truncated excerpts. Longer prompts can exceed the model's context window; this script sets `OLLAMA_CONTEXT_LENGTH=16384`, but you should check the server logs for truncation. The one-hour Slurm limit is inherited from the earlier project scripts and may require repeated QA submissions or adjustment to an allowed limit. Retrieval result directories refuse to overwrite a completed summary; choose a different `RUN_DIR` for a repeat.

After all four QA jobs finish and both retrieval summaries exist:

```bash
python scripts/qasper_tables.py results/qasper_validation_pgvector_reranker \
    --output results/qasper_validation_pgvector_reranker/tables.md
```

If `RUN_DIR` was changed, use that directory in the command. The table builder checks that retrieval samples, inputs and settings match, that QA manifests match except for the method, and that every QA run is complete. It refuses to report incomplete results. Compare the retrieval `question_ids` with the milestone's archived summary if the original sample needs independent confirmation. Preserve raw result files, logs, and manifests alongside the tables.
