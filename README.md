# Retrieval-augmented question answering

This repository evaluates QASPER question answering using BM25, dense retrieval,
hybrid retrieval with reciprocal-rank fusion, and hybrid retrieval followed by a
cross-encoder reranker. Each question searches only its own paper. The same
paragraph-aware chunks are used for all methods, and the model receives the
full text of the five selected chunks.

The experiments used `embeddinggemma:300m` for embeddings, `gemma4:e4b` for
answers, and `cross-encoder/ms-marco-MiniLM-L6-v2` for reranking. Dense search
used exact cosine search in PostgreSQL/pgvector; BM25 runs in memory. Chunks
target 256 tokens, with a maximum of 384 and 48-token overlap for long
paragraphs. Reranking uses up to 20 candidates, a 512-token input limit, and
returns five chunks.

## Architecture

```mermaid
flowchart TD
    subgraph Prep[Offline preprocessing]
        QRaw[QASPER source data] --> QPrep[QASPER loader, section parser, chunker]
        HRaw[HotpotQA source data] --> HPrep[HotpotQA loader, context parser, chunker]
        QPrep --> Art[(Processed split artifacts\nchunks, questions, evidence map)]
        HPrep --> Art
    end

    Art --> Load[Processed data loader]
    Load --> Corpus[Chunk corpus]
    Load --> Questions[Questions and evidence mappings]

    subgraph Retrieve[Retrieval]
        Corpus --> BM25[BM25 sparse index]
        Corpus --> Embed[Ollama embedding model]
        Embed --> Index[Optional vector indexer]
        Index --> VDB[(PostgreSQL + pgvector\npersistent chunk vectors and metadata)]
        Embed --> Dense[Dense retriever\nNumPy cache or optional pgvector backend]
        VDB -->|Optional ranked results: chunks, scores, metadata| Dense
        BM25 --> Fusion[Hybrid rank fusion]
        Dense --> Fusion
        BM25 --> Search[Retrieval pipeline]
        Dense --> Search
        Fusion --> Search
        Search --> Rerank[Optional cross encoder reranker]
    end

    Questions --> Runner[Experiment runner]
    Runner --> Search
    Search -->|Top evidence chunks| Prompt[Dataset prompt builder]
    Rerank -->|Optional reranked evidence| Prompt
    Prompt --> LLM[Ollama chat model]
    LLM --> Parse[Prediction parser]
    Parse --> Pred[(Prediction files)]
    Questions -->|Gold evidence| RetEval[Retrieval metrics]
    Search -->|Retrieved chunks when reranking is off| RetEval
    Rerank -->|Reranked chunks when enabled| RetEval
    Pred --> AnsEval[Answer and supporting fact evaluators]
```

## Setup

The commands below use Bash from the repository root. They require Python 3.11,
[Ollama](https://ollama.com/), Docker with Compose, and enough compute and disk
space for the models and dataset.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Start a dedicated Ollama server with the experiment's context length.
export OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_CONTEXT_LENGTH=16384
export OLLAMA_NUM_PARALLEL=1
ollama serve > ollama-qasper.log 2>&1 &
for i in {1..60}; do
  curl -fsS http://127.0.0.1:11435/api/tags >/dev/null && break
  sleep 1
done
curl -fsS http://127.0.0.1:11435/api/tags >/dev/null
ollama pull embeddinggemma:300m
ollama pull gemma4:e4b

# Use an alphanumeric password; keep it consistent with an existing volume.
export VECTOR_DB_PASSWORD='choose-a-local-password'
docker compose -f compose.vector-db.yml up -d
export VECTOR_DATABASE_URL="postgresql://cs6400:${VECTOR_DB_PASSWORD}@127.0.0.1:5433/cs6400"
```

Wait until `docker compose -f compose.vector-db.yml ps` shows the database as
healthy. The tokenizer, dataset, and cross-encoder download on first use.
The Ollama context setting must be present when the server starts; check its
log for prompt truncation. The reranker commands below use the CPU.

## Prepare QASPER and index embeddings

```bash
python data_preprocessing/prepare_qasper.py

# Build one embedding cache per split, then import it into pgvector.
for split in validation test; do
  python run_retrieval.py --dataset qasper --split "$split" --method dense \
    --limit 1 --embedding-model embeddinggemma:300m --dense-backend numpy \
    --embedding-cache-dir artifacts/qasper_embeddings \
    --output-dir "results/qasper/cache_setup/$split"
  python -m retrieval.index_vectors --dataset qasper --split "$split" \
    --embedding-model embeddinggemma:300m --cache-dir artifacts/qasper_embeddings
done
```

Preprocessing downloads the QASPER v0.3 train, validation, and test splits and
writes raw and processed data under `data_preprocessing/data/`. It reuses
existing raw files when all expected files exist; otherwise it downloads and
rewrites all three raw split files. See
`data_preprocessing/load_qasper.py` for the pinned dataset revision. Caches,
data, and results are Git-ignored. A matching cache may be reused instead of
re-embedding. Embedding generation can take time.

## Run the experiments

For retrieval, evaluate the same seeded subset of 100 validation questions
for all methods:

```bash
for method in all reranked; do
  python run_retrieval.py --dataset qasper --split validation --method "$method" \
    --limit 100 --seed 42 --top-k 5 --candidate-k 20 \
    --embedding-model embeddinggemma:300m --dense-backend pgvector \
    --vector-search exact --reranker-device cpu \
    --output-dir "results/qasper/retrieval_$method"
done
```

`all` runs BM25, dense, and hybrid; `reranked` runs hybrid plus the
cross-encoder. Each output directory contains a manifest, question-level
results, and a summary. Retrieval reports Recall@5, Precision@5, MRR@5, and
query latency; quality averages exclude questions without mapped evidence.
The reported validation sample had 82 evaluable questions out of 100.

For end-to-end QA, run all four methods on both complete splits:

```bash
for split in validation test; do
  for method in bm25 dense hybrid reranked; do
    python run_qasper_full.py --split "$split" --method "$method" \
      --model gemma4:e4b --embedding-model embeddinggemma:300m \
      --dense-backend pgvector --vector-search exact --reranker-device cpu \
      --top-k 5 --candidate-k 20 --max-tokens 512 --standardize-answers \
      --output-dir results/qasper/qa
  done
done
```

These runs use temperature 0, full chunks, and standardized `Yes`, `No`, and
`Unanswerable` instructions. Validation contains 1,005 questions and test
contains 1,451. Predictions and raw responses are saved per question; rerun an
identical command to resume an interrupted run. Use a fresh output directory
when settings or input data change. The recorded test split was also examined
at the milestone and is not an unseen test set.

## Score evidence

Each QA `summary.json` contains Answer F1 and the original exact-text Evidence
F1. After all four methods for a split finish, compute the paragraph-level
Evidence F1 used in our final tables:

```bash
for split in validation test; do
  python -m scripts.qasper_rescore_evidence --split "$split" \
    --input-root "results/qasper/qa/$split" \
    --processed-dir data_preprocessing/data/processed \
    --raw "data_preprocessing/data/raw/qasper/qasper-$split-v0.3.json" \
    --output-dir "results/qasper/${split}_paragraph_evidence"
done
```

If using an older validation file named `qasper-dev-v0.3.json`, pass that path
instead. The scorer projects selected chunks to fully visible source
paragraphs and compares them with each reference; partial paragraphs and
unmatched annotations remain in the evaluation. It reports all-question
scores and a common subset excluding questions with unparseable evidence
selections. The originally reported validation Answer F1 also used
`scripts/qasper_recover_answers.py` to recover answers from valid JSON that an
older parser had discarded; current runs use the updated parser directly.

## HotpotQA experiments

HotpotQA uses retrieved source sentences and maps selected evidence IDs back to
original article titles and sentence indices. Multi-hop runs accumulate evidence
across retrieval hops. Prepare the split, then run an experiment with the same
Ollama setup described above:

```bash
python data_preprocessing/prepare_hotpotqa.py --splits validation
python run_e2equery.py --dataset hotpot --split validation --method hybrid \
  --limit 100 --hops 2 --rerank
```

For the method, reranking, and hop combinations, use
`bash scripts/run_experiment_hotpot.sh`; set `LIMIT`, `METHODS`, or
`HOPS_VALUES` to adjust the run. Predictions and per-attempt latencies are
saved under `predictions/hotpot/`. To evaluate the combinations, ensure the
HotpotQA gold file is at `data/hotpot/validation.json`, then run
`bash scripts/evaluate_hotpot.sh`. The script uses `--eval_subset` and writes
`predictions/hotpot/evaluation.csv` by default. HotpotQA evaluation filters
questions to those represented in the processed split; preprocess the full
split when a full evaluation is required.

## Reproducibility and tests

Run manifests record input and code hashes plus model and retrieval settings.
Exact scores may vary with model versions and hardware; compare manifests and
model digests when reproducing reported results. Results are generated locally
and are not included in Git. The reported validation run used the team's
`qasper-dev-v0.3.json` and corresponding processed `dev` files; reproducing its
exact inputs requires those files and their original manifests. A fresh
download uses the `validation` filename and must be checked for equivalence.
The PACE instructions in
[`scripts/QASPER_PACE.md`](scripts/QASPER_PACE.md) describe a separate setup;
its batch script does not enable the standardized-answer prompt by default.

```bash
python -m unittest discover -s tests
```

The live pgvector test is skipped unless `TEST_VECTOR_DATABASE_URL` is set.
