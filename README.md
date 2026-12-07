# CS6400-Project
## Report Guide and Code References

Use this map to connect report sections to the implementation and generated artifacts. The report should distinguish measured results from design choices and explain what the results show.

- **1. Introduction** — Summarize the retrieval problem, motivation, contributions, and findings. Base findings on the experiment outputs below.
- **2. Design and Implementation**
  - **System architecture:** The Mermaid diagram above summarizes preprocessing through retrieval, answer generation, and evaluation. Dataset processing is implemented in `data_preprocessing/`; prompt construction is in `query/prompts.py`.
  - **Proposed approach:** `retrieval/pipeline.py` combines BM25, dense, and hybrid retrieval. The component implementations are in `retrieval/bm25.py`, `retrieval/dense.py`, and `retrieval/fusion.py`. Optional cross-encoder reranking is in `retrieval/reranker.py`.
  - **Implementation details:** `run_e2equery.py` defines the end-to-end model defaults and experiment options. The current dense retrieval implementation uses Ollama embeddings with a local NumPy cache; pgvector support is optional work on the `vector_db` branch.
- **3. Experimental Setup**
  - `run_retrieval.py` evaluates QASPER or HotpotQA using the selected split, shared processed chunks, and BM25, dense, or hybrid retrieval. `--limit` selects a reproducible sample (seed 42); `--limit 0` runs all available questions.
  - `run_e2equery.py` runs answer-generation experiments. Record the dataset split, sample limit, retrieval method, top-k, reranking setting, and HotpotQA hop count used for each result. The defaults and commands in this README are examples, not a substitute for reporting the actual run configuration.
  - Record hardware and software environment details for the actual experiment; they are machine- and run-specific.
- **4. Evaluation**
  - **Retrieval quality:** `evaluation/retrieval_metrics.py` calculates Recall@k, Precision@k, and MRR@k against mapped relevant chunk IDs. `run_retrieval.py` writes `summary.json` and per-question `results.jsonl` under `artifacts/dataset_retrieval/<dataset>/<split>/` by default. Questions without mapped evidence are excluded from retrieval metric averages.
  - **End-to-end QA and provenance:** `run_e2equery.py` writes predictions with the selected supporting evidence. `query/evaluate_qasper.py` and `query/evaluate_hotpot.py` compute answer and evidence/supporting-fact metrics. The scripts `query/evaluate_qasper_all.py` and `scripts/evaluate_hotpot.sh` aggregate results into `predictions/qasper/qasper_results.csv` and, by default, `predictions/hotpot/evaluation.csv`.
  - **System performance:** Retrieval query timing is recorded in retrieval result files; end-to-end attempt latency is written alongside predictions as `.latency.jsonl`. Report the measured values and the settings under which they were collected.
  - **Analysis:** Compare the same split, chunk corpus, and metric settings across BM25, dense, and hybrid runs. Use examples from prediction files to discuss evidence quality, and use reranking, hop-count, or other controlled runs for ablations where available.
- **5. Lessons Learned** — Describe design changes, unsuccessful approaches, trade-offs, and takeaways based on the project work and observed runs; these are not generated automatically by the code.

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

## 1. Installation

Create and activate the Conda environment, then install the project dependencies.

```sh
conda create -n db_project python=3.11 -y
conda activate db_project
pip install -r requirements.txt
```

## 2. Start the LLM Server

Start Ollama with the Gemma 4e4b model:

```sh
ollama run gemma4:e4b 
```

Keep the model available while running experiments.

## 3. Process Datasets

Run the preprocessing scripts to prepare QASPER and HotpotQA for retrieval-augmented generation (RAG).

```sh
python data_preprocessing/prepare_qasper.py
python data_preprocessing/prepare_hotpotqa.py
```

The preprocessing scripts generate raw and processed data as needed. Processed data is organized by dataset split under `data/processed/`.

Expected directory structure:

```text
data/
├── raw/
└── processed/
    ├── qasper/
    │   ├── train/
    │   ├── validation/
    │   └── test/
    └── hotpotqa/
        ├── train/
        └── validation/
```

Each processed split contains the following files:

- `chunks.jsonl` — text chunks prepared for embedding and retrieval.
- `questions.jsonl` — questions and associated metadata.
- `evidence_chunk_map.jsonl` — mappings between evidence and chunks.
- `preprocessing_report.json` — preprocessing statistics and validation information.

## 4. Load Processed Data

Use `load_processed_data.py` and its `load_processed_split()` function to load a processed dataset split. This avoids manually reading the JSONL files.

```python
from load_processed_data import load_processed_split

# Load a processed split
data = load_processed_split("train", dataset="hotpot")
# Or use QASPER:
# data = load_processed_split("train", dataset="qasper")

chunks = data["chunks"]
questions = data["questions"]
evidence_chunk_map = data["evidence_chunk_map"]

# Text to embed and index in a vector database
texts = [chunk["text"] for chunk in chunks]

# IDs and metadata alongside the text
chunk_ids = [chunk["chunk_id"] for chunk in chunks]
```

Use `"train"`, `"validation"`, or `"test"` as the split name when that split has been generated for the selected dataset.

Refer to the comments and documentation at the top of `load_processed_data.py` for details about the loader's arguments and returned data.

## 5. Test Retrieval

To test retrieval on preprocessed dataset questions:

```sh
python data_preprocessing/prepare_qasper.py
python run_retrieval.py --dataset qasper --split validation --method bm25 --limit 5

python data_preprocessing/prepare_hotpotqa.py
python run_retrieval.py --dataset hotpot --split validation --method all --limit 20
```

The runner loads saved chunks through `load_processed_split()` and joins evidence
by question ID. QASPER searches within each question's paper; HotpotQA searches
all chunks in the selected split. QASPER annotations are combined into one set
of relevant chunk IDs per question. Questions without mapped evidence run but
are excluded from metric averages. Use `--limit 0` for all questions.
The default data root is `data_preprocessing/data/processed/`; override it with
`--processed-dir`. Full results and Recall/Precision/MRR at k are saved under
`artifacts/dataset_retrieval/<dataset>/<split>/`, replacing the previous run.
BM25 runs locally. Dense/hybrid require Ollama and `qwen3-embedding:8b`
(`ollama pull qwen3-embedding:8b`). HotpotQA queries are restricted to IDs present
in the processed split, so quick runs stay aligned with the indexed corpus. For full
evaluation, preprocess the full split with `python data_preprocessing/prepare_hotpotqa.py`
before running `run_e2equery.py`.

### PostgreSQL / pgvector backend

The default dense backend remains NumPy. Use `--dense-backend pgvector` to
search persistent PostgreSQL vectors for dense and hybrid retrieval. BM25
continues to use the shared chunks locally. Preprocessing is unchanged.

Install the updated dependencies with `python -m pip install -r requirements.txt`.
For a local database, install/start Docker Desktop and run these commands in
Git Bash from the repository root (choose your own URL-safe password):

```sh
export VECTOR_DB_PASSWORD='choose-a-password'
docker compose -f compose.vector-db.yml up -d --wait
export VECTOR_DATABASE_URL="postgresql://cs6400:${VECTOR_DB_PASSWORD}@localhost:5433/cs6400"
```

PowerShell uses `$env:VECTOR_DB_PASSWORD = 'choose-a-password'` and
`$env:VECTOR_DATABASE_URL = "postgresql://cs6400:$($env:VECTOR_DB_PASSWORD)@localhost:5433/cs6400"`
instead of `export`. The Docker volume retains database contents across restarts.
Stop it with `docker compose -f compose.vector-db.yml down`; restarting it reuses
the volume. An existing PostgreSQL server with pgvector installed also works:
set `VECTOR_DATABASE_URL` to that server. Import requires permission to enable
the extension and create tables/indexes in the active schema.

Import each dataset/split once from its existing embedding cache:

```sh
python -m retrieval.index_vectors --dataset qasper --split validation --cache-dir artifacts/dataset_retrieval/embeddings --hnsw
```

The importer reuses `DenseRetriever`'s cache checks and row alignment, including
supported legacy caches. It does not generate embeddings. It stores the full
chunk metadata and vectors using a transactional COPY import. Repeating an
identical import reuses the collection; adding `--hnsw` builds its cosine index.
Model, dataset/split, chunk text, IDs and provenance identify each collection;
changed inputs create a separate collection, preserving prior experiments.
Vector checksums reject an incompatible reimport into an existing collection.

Run the same retrieval experiment against the database:

```sh
python run_retrieval.py --dataset qasper --split validation --method all --limit 100 --seed 42 --dense-backend pgvector --output-dir results/pgvector_exact
```

Query runs do not load the `.npy` corpus or re-embed chunks. They validate the
collection identity, embed each question with the selected Ollama embedding
model, and search PostgreSQL. Results retain the same chunk metadata, ranks,
and cosine-similarity scores used by the NumPy pipeline. The original cache
files are needed for import, not subsequent database searches. `--require-cache`
applies only to the NumPy backend; pgvector always requires a matching import.
The connection URL is read from the environment and is not saved in manifests.

Exact cosine search is the default for comparable baseline measurements.
`--vector-search hnsw --vector-ef-search 100` enables approximate global search
when the collection has an HNSW index. Approximate search can change retrieval
quality and may return fewer than k results; measure quality as well as latency.
Paper-restricted QASPER queries always use exact filtered search, even in HNSW
mode, to avoid losing results through ANN post-filtering. HNSW therefore mainly
benefits global searches such as HotpotQA; a database is not guaranteed to be
faster than NumPy for small corpora or paper-restricted searches.

Full QASPER answer/evidence scoring supports the same backend:

```sh
python run_qasper_full.py --split validation --method hybrid --standardize-answers --dense-backend pgvector --output-dir results/qasper_pgvector
```

`run_e2equery.py` also accepts the backend options for its retrieval-based QASPER
path. Its existing HotpotQA QA path uses supplied context; use `run_retrieval.py`
to compare database retrieval on HotpotQA. For PACE, provide a reachable database
URL and export `DENSE_BACKEND=pgvector` to `scripts/run_retrieval_experiment.sbatch`.
The Compose setup above is for local Docker; it is not a PACE service launcher.

Offline tests: `python -m unittest retrieval.test_vector_db`.
To also test live COPY import, cosine parity, document filters, HNSW, and
idempotency, set `TEST_VECTOR_DATABASE_URL` to a disposable test database and
rerun that command. Integration tests create and remove an isolated test schema.

## 6. Process the Evaluation Dataset

Prepare the dataset used by the evaluation pipeline:

```sh
python query/process_dataset_for_eval.py
```

## 7. Run Experiments

Dataset prompt templates live in `query/prompts.py`. The QASPER helper in
`query/pipeline.py` retrieves evidence and passes it to the prompt builder.
Both `run_e2equery.py` and `run_qasper_full.py` use these shared modules;
`query/llm_utils.py` sends the resulting prompts to Ollama.

Use `--standardize-answers` to request exact `Unanswerable`, `Yes`, and `No`
wording in the QASPER prompt. Full-run manifests track the shared query modules;
older manifests with the previous runner-based fingerprint require a fresh
output directory even when prompt text is unchanged. Keep previous results
for comparison.

Run the experiment script, e.g.

```sh
python run_e2equery.py --dataset qasper --split train --limit 100
```
`--limit` is a sample count. Positive values randomly select that many examples
(or the full split if it is smaller), reproducibly using seed 42. Omit `--limit`
or use `--limit 0` to run the full split.
Run all experiment, e.g.

```sh
bash scripts/run_experiment.sh
```

## 8. Evaluate Results

Run the evaluation scripts for QASPER and HotpotQA:

```sh
python query/evaluate_qasper_all.py 
bash scripts/evaluate_hotspot.sh
```

Evaluate Subset 
```sh
python query/evaluate_qasper.py \
      --gold data/qasper/{split}.json \
      --predictions predictions/qasper/{split}_{method}.jsonl \
      --eval_subset

python query/evaluate_hotpot.py \
            --gold_file data/hotpot/${split}.json \
            --prediction_file predictions/hotpot/${split}_${method}.jsonl  \
            --eval_subset
```
Arguments:

--eval_subset: Evaluate only samples with existing predictions (both answer and supporting-fact predictions). Otherwise, missing predictions are counted as zero scores.

Check the scripts for their expected input paths and output formats before running evaluation.

## Related Links

- **QASPER**
  - [GitHub — QASPER LED baseline evaluator](https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py)
- **HotpotQA**
  - [Official website](https://hotpotqa.github.io/)
  - [GitHub repository](https://github.com/hotpotqa/hotpot)
