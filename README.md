# CS6400 Project: Code and Evidence Guide

## Report-to-code map
### Section 2.2 Proposed Approach
- `data_preprocessing/prepare_qasper.py::prepare_split()` and `data_preprocessing/prepare_hotpotqa.py::prepare_split()` create dataset-specific section records, questions, and chunk/evidence mappings.
- `data_preprocessing/chunking.py::build_chunks()` splits source sections into retrieval units; `data_preprocessing/section_parser.py` parses paper sections; `data_preprocessing/qasper_annotations.py` and `hotpotqa_annotations.py` map gold evidence to chunks.
- `data_preprocessing/load_processed_data.py::load_processed_split()` reads prepared split artifacts. Preprocessing outputs are generated under `data_preprocessing/data/processed/` and are not committed here.
- `retrieval/bm25.py::BM25Retriever` implements sparse BM25 retrieval.
- `retrieval/dense.py::DenseRetriever` embeds queries and chunks through Ollama and supports a local NumPy embedding cache; `retrieval/build_embeddings.py` builds that cache.
- `retrieval/fusion.py::reciprocal_rank_fusion()` combines ranked lists. `retrieval/pipeline.py::RetrievalPipeline` selects BM25, dense, or hybrid retrieval.
- `run_retrieval.py::prepare_inputs()` and `main()` run retrieval-only comparisons. Metrics are implemented in `evaluation/retrieval_metrics.py` (`recall_at_k`, `precision_at_k`, `reciprocal_rank`).
- `run_e2equery.py::query_qasper()` and `query_hotpot()` run dataset-specific inference; `main()` parses run configuration and dispatches the experiment.
- `query/pipeline.py::get_qasper_prompts()` and `query/prompts.py::get_qasper_prompt()` / `get_hotpot_prompt()` assemble evidence-aware prompts. `query/llm_utils.py` calls the Ollama chat model.

### Section 2.3 Implementation Details
- `retrieval/vector_db.py` and `retrieval/index_vectors.py` implement the optional PostgreSQL/pgvector storage and indexing path. It is not the default backend.
- `retrieval/reranker.py::Reranker` implements optional cross-encoder reranking.

### Section 3.1 QASPER

The paths below describe the QASPER code in `main` after PR #23. This
documentation branch also contains the report CSVs under `predictions/qasper/`.

**Code and contributions.** The team implemented or modified the project code
below; the pretrained models, libraries, and adapted evaluator are reused as
identified separately.

- Data preparation: `data_preprocessing/load_qasper.py::load_qasper()` loads
  QASPER v0.3; `section_parser.py::parse_sections()` parses paper sections;
  `chunking.py::build_chunks()` constructs text chunks and retains source
  metadata; and `qasper_annotations.py::parse_questions()` and `map_evidence()`
  process answers and map evidence to chunks. `prepare_qasper.py::prepare_split()`
  writes the processed split files, which `load_processed_data.py::load_processed_split()`
  reads. All these paths are under `data_preprocessing/`.
- Retrieval: `retrieval/bm25.py::BM25Retriever` implements lexical BM25;
  `retrieval/dense.py::DenseRetriever` embeds and searches chunks;
  `retrieval/fusion.py::reciprocal_rank_fusion()` combines sparse and dense
  rankings; and `retrieval/pipeline.py::RetrievalPipeline.search()` selects a
  method, supports restricting retrieval to a paper, and optionally reranks
  candidates. The QASPER caller passes the question's paper ID.
  `retrieval/reranker.py::Reranker` wraps a pretrained
  cross-encoder. `retrieval/index_vectors.py` and `retrieval/vector_db.py`
  import embeddings and perform optional PostgreSQL/pgvector search.
- Answer generation: `query/pipeline.py::get_qasper_prompts()` retrieves evidence;
  `query/prompts.py::get_qasper_prompt()` builds the prompt; and
  `query/llm_utils.py::chat()` and `get_qasper_prediction()` call Ollama and
  parse the answer and selected evidence. `run_qasper_full.py::main()` runs and
  checkpoints one split and method. These preparation, retrieval, and generation
  components correspond to the QASPER flow in the report's Figure 1.
- Evaluation: `evaluation/retrieval_metrics.py` implements Recall@k,
  Precision@k, and reciprocal rank. `evaluation/qasper_evidence.py::ParagraphCorpus`
  and `scripts/qasper_rescore_evidence.py` project selected chunks to source
  paragraphs and compute the Evidence F1 used in the report. The team also
  wrote `scripts/qasper_recover_answers.py` to recover valid answers discarded
  by the earlier parser without rerunning the model.

The project reuses the QASPER dataset, the pretrained `embeddinggemma:300m`,
`gemma4:e4b`, and `cross-encoder/ms-marco-MiniLM-L6-v2` models, the
Sentence Transformers and Ollama libraries, and PostgreSQL/pgvector. The
answer evaluator in `query/evaluate_qasper.py` is adapted from the
[QASPER LED baseline evaluator](https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py),
which in turn uses SQuAD-style answer normalization and token F1. The team did
not train these pretrained models.

### Section 3.2 HotpotQA
- `run_experiment_hotpot.sh`: run the QA experiment for Hotpot.

### Section 3.3 Evaluation Metrics
- `query/evaluate_qasper.py::evaluate()` scores QASPER answers and evidence. `query/evaluate_hotpot.py::eval()` scores HotpotQA answers and supporting facts. `query/evaluate_qasper_all.py` aggregates QASPER split evaluations. These evaluation codes are mainly adopted from the original repo.

### Section 4.1 QASPER Results

| Report evidence | Experiment and result files |
|---|---|
| **Table 3: retrieval** | `run_retrieval.py` runs BM25, dense, hybrid, and hybrid + reranker. The reported run used 100 validation questions sampled with seed 42, top-k 5 and candidate-k 20; quality metrics use the 82 questions with mapped evidence, while latency uses all 100. Exact pgvector search and the CPU reranker were used. The reported table is [`predictions/qasper/qasper_retrieval.csv`](predictions/qasper/qasper_retrieval.csv). |
| **Table 4: end-to-end QA** | `run_qasper_full.py` runs each of the four methods on all 1,005 validation and 1,451 test questions. The reported settings used full evidence chunks, `--standardize-answers`, temperature 0, a 16,384-token Ollama context, and a 512-token generation limit. The reported table is [`predictions/qasper/qasper_end_to_end.csv`](predictions/qasper/qasper_end_to_end.csv). |

For Table 4, validation Answer F1 was recomputed with
`scripts/qasper_recover_answers.py` using saved responses. Both splits' Evidence
F1 was recomputed with `scripts/qasper_rescore_evidence.py`; it is paragraph
projection, rather than the original exact-text score in the QA `summary.json`.
The original local audits are `results/qasper_local_standardized_answer_recovery/audit.json`,
`results/qasper_local_paragraph_evidence/summary.json`, and
`results/qasper_local_test_paragraph_evidence/summary.json`. Retrieval run
summaries and per-question outputs are under
`results/qasper_local_100_after_prompt_change/`, and QA manifests, predictions,
responses, and summaries are under `results/qasper_local_standardized_full/qa/`.
These `results/` files are local artifacts and are Git-ignored; the two CSVs above
are the committed report tables, not the underlying per-question records.

The full commands and prerequisites for rerunning QASPER are in the QASPER
experiment guide in `main`'s README. `scripts/qasper_tables.py` makes a
validation Markdown table from run summaries, but its original Evidence F1 and
unrecovered answer scores are not the final rescored Table 4. The recorded
validation run used the team's `qasper-dev-v0.3.json` and corresponding
processed `dev` files; exact reproduction requires those inputs and the original
experiment code. The reported results also used the earlier QASPER reranker
implementation; `main` uses the subsequently restored reranker, so fresh
results can differ. The test split was previously examined at the milestone.

### Section 4.2 HotpotQA Results
- `scripts/evaluate_hotpot.sh`: scripts to generate Table 5 results
- `predictions/hotpot/evaluation.csv`: metrics used in Table 5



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
