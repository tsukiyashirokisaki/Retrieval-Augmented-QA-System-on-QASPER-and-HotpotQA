# Report-to-Code Guide

Section-by-section map from the CS6400 project report to the code, plus full setup and experiment instructions. For an overview of the project, see the [main README](../README.md).

## Report-to-code map

### Section 2.1 System Architecture (Figure 1)
- The Mermaid diagram under **Architecture** below is the source for Figure 1. The figure in the paper was rendered with Google Gemini (see the report's AI disclosure). Component names in the diagram map to the files listed in 2.2 and 2.3.

### Section 2.2 Proposed Approach
- `data_preprocessing/prepare_qasper.py::prepare_split()` and `data_preprocessing/prepare_hotpotqa.py::prepare_split()` create dataset-specific section records, questions, and chunk/evidence mappings.
- `data_preprocessing/chunking.py::build_chunks()` splits source sections into retrieval units. Chunking is dataset-specific:
  - **QASPER:** paragraph-aware. The reported experiments used chunks that packed short paragraphs toward a 256-token target. The current chunker keeps each normal paragraph separate; paragraphs exceeding 384 tokens are split into windows with 48-token overlap. Tokens are counted with the all-MiniLM-L6-v2 tokenizer, and each chunk retains its source paragraph references.
  - **HotpotQA:** one source sentence per chunk, so chunk IDs align with the (title, sentence index) supporting-fact annotations.
  `data_preprocessing/section_parser.py` parses paper sections; `data_preprocessing/qasper_annotations.py` and `hotpotqa_annotations.py` map gold evidence to chunks.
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

- **Figure 1 and QASPER pipeline:** The shared preprocessing, retrieval, and
  prompt components are mapped in Sections 2.2 and 2.3 above. For QASPER,
  `data_preprocessing/qasper_annotations.py::parse_questions()` and
  `map_evidence()` prepare question annotations and evidence mappings;
  `query/pipeline.py::get_qasper_prompts()` searches each question's paper;
  `query/llm_utils.py::get_qasper_prediction()` parses the answer and evidence.
- **QASPER evaluation:** `run_qasper_full.py::main()` runs and checkpoints QA;
  `evaluation/qasper_evidence.py::ParagraphCorpus` and
  `scripts/qasper_rescore_evidence.py` implement the paragraph-projected
  evidence scoring used in the report. `scripts/qasper_recover_answers.py`
  recovers valid answers lost by the earlier parser.

## Contributions and reused code
| Component | Written or modified by the team | Reused / adapted from |
|---|---|---|
| Preprocessing, chunking, evidence-to-chunk mapping (`data_preprocessing/`) | Written by the team | Dataset files from QASPER / HotpotQA |
| `retrieval/bm25.py` | Written by the team | None (Okapi BM25 implemented from scratch following Robertson and Zaragoza, 2009) |
| `retrieval/dense.py`, `build_embeddings.py`, `fusion.py`, `pipeline.py` | Written by the team | Ollama + `embeddinggemma:300m` |
| `retrieval/vector_db.py`, `index_vectors.py` | Written by the team | PostgreSQL, pgvector |
| `retrieval/reranker.py` | Wrapper, candidate handling | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Prompting, parsing, multi-hop logic (`query/pipeline.py`, `prompts.py`, `llm_utils.py`) | Written by the team | Gemma 4:E4B via Ollama |
| `run_retrieval.py`, `run_e2equery.py`, `run_qasper_full.py`, experiment scripts | Written by the team | None |
| Paragraph-projected evidence scoring (`evaluation/qasper_evidence.py`, `scripts/qasper_rescore_evidence.py`) | Written by the team | None |
| `query/evaluate_qasper.py` | Modified | [QASPER baseline evaluator](https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py) |
| `query/evaluate_hotpot.py` | Modified | [Official HotpotQA evaluation script](https://github.com/hotpotqa/hotpot) |

**AI-assisted code:** per the report's disclosure, OpenAI Codex and ChatGPT were
used to generate and debug code, including the HotpotQA experiment code. The
team reviewed all generated code against the project requirements.

**Section 3.2 HotpotQA**
- `scripts/run_experiment_hotpot.sh`: runs the HotpotQA QA experiment (all method / rerank / hop configurations) on the 100-question validation sample.
- `queue_run1.ps1`: queues the retrieval runs that generate the Table 2 configurations (12 = 3 methods x rerank on/off x 1 or 2 hops).
- `csv_convert_hotpot_retrieval.py`: converts raw retrieval outputs into CSVs; its default output is `artifacts/hotpot_validation_retrieval_csv/`. The report CSVs are in `results/hotpot_validation_retrieval_csv/`.
- Hardware: HotpotQA QA ran on a GTX 1660 Ti / Core i7-9750H machine and QASPER on an RTX 4050 / Ryzen 7 7435HS machine, so latencies are not comparable across benchmarks.

### Section 3.3 Evaluation Metrics
- `query/evaluate_qasper.py::evaluate()` scores QASPER answers and evidence. `query/evaluate_hotpot.py::eval()` scores HotpotQA answers and supporting facts. `query/evaluate_qasper_all.py` builds the QASPER report CSVs from run summaries and paragraph-evidence rescoring. The dataset evaluators are mainly adopted from the original repositories.

### Section 4.1 QASPER Results

- **Table 3:** `run_retrieval.py` produces the retrieval measurements;
  [`predictions/qasper/qasper_retrieval.csv`](../predictions/qasper/qasper_retrieval.csv)
  contains the reported table.
- **Table 4:** `run_qasper_full.py` produces QA predictions; answer recovery and
  paragraph evidence rescoring produce the reported scores in
  [`predictions/qasper/qasper_end_to_end.csv`](../predictions/qasper/qasper_end_to_end.csv).

The CSVs contain the report tables. The underlying run summaries, predictions,
responses and scoring audits are local `results/` artifacts not included in the
repository: the
reported runs are under `qasper_local_100_after_prompt_change/` and
`qasper_local_standardized_full/`, with rescoring audits under
`qasper_local_standardized_answer_recovery/`, `qasper_local_paragraph_evidence/`
and `qasper_local_test_paragraph_evidence/`. Experiment settings, commands and
reproducibility limitations are in the [QASPER experiment guide](#qasper-experiment-guide) below.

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

The preprocessing scripts generate raw and processed data as needed. Data is stored under `data_preprocessing/data/`, with processed files organized by dataset and split.

Expected directory structure:

```text
data_preprocessing/data/
├── raw/
└── processed/
    ├── qasper/
    │   ├── train/
    │   ├── validation/
    │   └── test/
    └── hotpot/
        ├── train/
        └── validation/
```

Each processed split contains the following files:

- `chunks_<dataset>.jsonl` — text chunks prepared for embedding and retrieval.
- `questions_<dataset>.jsonl` — questions and associated metadata.
- `evidence_chunk_map_<dataset>.jsonl` — mappings between evidence and chunks.
- `preprocessing_report_<dataset>.json` — preprocessing statistics and validation information.

## 4. Load Processed Data

Use `load_processed_data.py` and its `load_processed_split()` function to load a processed dataset split. This avoids manually reading the JSONL files.

```python
from data_preprocessing.load_processed_data import load_processed_split

# Load a processed split
data = load_processed_split("train", dataset="hotpot")
# Or use QASPER:
# data = load_processed_split("train", dataset="qasper")

chunks = data["chunks"]
questions = data["questions"]
evidence_chunk_map = data["evidence"]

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
BM25 runs locally. Dense/hybrid require Ollama and `embeddinggemma:300m`
(`ollama pull embeddinggemma:300m`). HotpotQA queries are restricted to IDs present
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

`run_e2equery.py` also accepts the backend options for its QASPER and HotpotQA
retrieval paths. HotpotQA maps retrieved sentences to the question's supplied
context for provenance. For PACE, provide a reachable database
URL and export `DENSE_BACKEND=pgvector` to `scripts/run_retrieval_experiment.sbatch`.
The Compose setup above is for local Docker; it is not a PACE service launcher.

Offline tests: `python -m unittest tests.test_vector_db`.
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
Run the dataset-specific experiment scripts, e.g.

```sh
bash scripts/run_experiment_qasper.sh
bash scripts/run_experiment_hotpot.sh
```

After completing the [QASPER setup](#setup), the QASPER script runs the full
report workflow: data preparation when needed, embedding cache and pgvector
indexing, retrieval, QA, evidence rescoring, and CSV generation. It writes to a
new timestamped `results/qasper_report_*` directory. Set `QASPER_RUN_DIR` to
choose a different new directory, `QASPER_CACHE_DIR` to reuse an embedding
cache, or `PYTHON` to select the Python executable. The script will not reuse
an existing run directory. If interrupted, individual QA commands in the guide
can resume their matching outputs.

## 8. Evaluate Results

For QASPER's four-method, full-split evaluation and paragraph-projected evidence
scoring used in the final table, follow the [QASPER experiment guide](#qasper-experiment-guide)
below. To evaluate HotpotQA predictions, run:

```sh
bash scripts/evaluate_hotpot.sh
```

Evaluate Subset 
```sh
python query/evaluate_qasper.py \
      --gold data/qasper/{split}.json \
      --predictions predictions/qasper/{split}_{method}_hops1.jsonl \
      --eval_subset

python query/evaluate_hotpot.py \
            --gold_file data/hotpot/${split}.json \
            --prediction_file predictions/hotpot/${split}_${method}_hops1.jsonl  \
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

## QASPER experiment guide

This repository evaluates QASPER question answering using BM25, dense retrieval,
hybrid retrieval with reciprocal-rank fusion, and hybrid retrieval followed by a
cross-encoder reranker. Each question searches only its own paper. The same
paragraph-aware chunks are used for all methods, and the model receives the
full text of the five selected chunks.

The experiments used `embeddinggemma:300m` for embeddings, `gemma4:e4b` for
answers, and `cross-encoder/ms-marco-MiniLM-L6-v2` for reranking. Dense search
used exact cosine search in PostgreSQL/pgvector; BM25 runs in memory. The reported
chunks targeted 256 tokens, with a maximum of 384 and 48-token overlap for long
paragraphs. Reranking uses up to 20 candidates, a 512-token input limit, and
returns five chunks.

### Setup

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

### Prepare QASPER and index embeddings

The following manual steps are alternatives to running
`bash scripts/run_experiment_qasper.sh` after setup.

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
data and embedding caches are Git-ignored; generated `results/` may appear as
untracked files. A matching cache may be reused instead of
re-embedding. Embedding generation can take time.

### Run the experiments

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

### Score evidence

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

### Generate QASPER CSV tables

After the retrieval and QA runs and both evidence-rescoring commands complete,
generate the two report-format CSVs from their summaries:

```bash
python query/evaluate_qasper_all.py \
  --retrieval-summary results/qasper/retrieval_all/qasper/validation/summary.json \
  --reranked-summary results/qasper/retrieval_reranked/qasper/validation/summary.json \
  --qa-root results/qasper/qa \
  --validation-evidence results/qasper/validation_paragraph_evidence/summary.json \
  --test-evidence results/qasper/test_paragraph_evidence/summary.json \
  --output-dir artifacts/qasper_csv
```

This writes `qasper_retrieval.csv` and `qasper_end_to_end.csv` to a fresh output
directory and checks that the evidence audits match the QA files. For the older
reported validation run, additionally supply
`--validation-answer-recovery <path-to-answer-recovery-audit.json>`; fresh runs
using the updated parser do not need that audit. The original run artifacts and
audit are local and are not committed, so exact reconstruction of the submitted
CSVs requires those original files.

### Reproducibility and tests

The reported QASPER scores used the original experiment's processed inputs and
reranker implementation, which may differ from the current code and fresh inputs.
The reported QASPER chunks packed short paragraphs; the current chunker keeps
normal paragraphs separate. Rerun results may therefore vary.
Run manifests record input and code hashes plus model and retrieval settings.
Exact scores may vary with model versions and hardware; compare manifests and
model digests when reproducing reported results. The original per-question run
artifacts are local and not included in Git; report tables are in
`predictions/qasper/`. The reported validation run used the team's
`qasper-dev-v0.3.json` and corresponding processed `dev` files; reproducing its
exact inputs requires those files and their original manifests. A fresh
download uses the `validation` filename and must be checked for equivalence.
The PACE instructions in
[`scripts/QASPER_PACE.md`](../scripts/QASPER_PACE.md) describe a separate setup;
its batch script does not enable the standardized-answer prompt by default.

```bash
python -m unittest discover -s tests
```

Two reranker tests currently fail because they expect the original candidate
metadata, while the current reranker returns updated ranks and scores.
The live pgvector test is skipped unless `TEST_VECTOR_DATABASE_URL` is set.

## HotpotQA Retrieval Experiments and CSV Conversion

### 1. Run retrieval experiments

Run the following command to execute all 12 experiments (BM25, dense, and hybrid; one-hop and two-hop; reranking enabled and disabled). It uses `python` from the active environment; pass `-Python <path>` to use another executable:
```powershell
.\queue_run1.ps1
```

### 2. Convert retrieval results to CSV

After the retrieval experiments finish, run the CSV conversion script:

```powershell
python csv_convert_hotpot_retrieval.py
```

The script reads the retrieval results from the JSONL files and converts them into CSV format. It processes each question and extracts its question-level information, including:

- `question_id` and `question`
- Retrieval `method` and `latency_seconds`
- Evaluation metrics: `recall@k`, `precision@k`, and `mrr@k`
- `relevant_chunk_ids`

It also flattens the retrieved hits so that **each retrieved chunk is represented by a separate CSV row**. Each row includes:

- `rank`
- `chunk_id`
- `doc_id`
- `title`
- `text`
- `score`

Question-level information is repeated for each retrieved chunk belonging to the same question. Questions with no retrieved hits are preserved as rows with empty hit fields.

The resulting CSV files contain the following columns:

```text
question_id
question
method
latency_seconds
recall@k
precision@k
mrr@k
relevant_chunk_ids
rank
chunk_id
doc_id
title
text
score
```

The script saves one CSV per experiment configuration in:

```text
artifacts/hotpot_validation_retrieval_csv/
```

CSV files are written with `utf-8-sig` encoding for compatibility with spreadsheet applications.

The converter reads the nested `hotpot/validation/results.jsonl` files produced
by `queue_run1.ps1`. Use `--input-dir` and `--output-dir` to choose other
locations. The committed report CSVs in `results/hotpot_validation_retrieval_csv/`
are not overwritten by the default command.
