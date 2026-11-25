# CS6400-Project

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
BM25 runs locally. Dense/hybrid require Ollama and `embeddinggemma:300m`
(`ollama pull embeddinggemma:300m`). Current HotpotQA preprocessing caps train/validation
at 100 records; remove the temporary cap in `prepare_hotpotqa.py` for a full run.

### Cross-encoder reranking

The `reranked` method retrieves up to `--candidate-k` passages from each of
BM25 and dense retrieval, merges them with RRF, keeps the top `candidate-k`
unique candidates (at least `top-k`), and scores each query/passage pair with
`cross-encoder/ms-marco-MiniLM-L6-v2`. It returns the top `--top-k` passages.
Existing embedding caches are reused; no new corpus embeddings are needed.
The model downloads from Hugging Face on first use, through the existing
`sentence-transformers` dependency. CUDA is used automatically when available;
use `--reranker-device cpu` to force CPU execution.

Compare all four methods on the same validation sample:

```sh
python run_retrieval.py --dataset qasper --split validation --method all --limit 100 --seed 42 --embedding-cache-dir artifacts/dataset_retrieval/embeddings --require-cache --output-dir results/reranker_validation
```

`--method all` now includes `reranked`. Use `--method reranked` to run only
hybrid plus reranking. HotpotQA direct retrieval uses the same options.
Results retain chunk provenance and the original fused `retrieval_score` and
`retrieval_rank`; `score` and `rank` describe the cross-encoder ordering.
Scores are relevance scores, not calibrated probabilities. The reranker sees
the full stored passage, truncated with the query to 512 model tokens by default.
Configure `--reranker-model`, `--reranker-device`, `--reranker-batch-size`, and
`--reranker-max-length` as needed. Reranker loading is recorded separately;
reported query latency includes candidate retrieval and cross-encoder scoring.

For full QASPER answer/evidence F1 with the same answer prompt:

```sh
python run_qasper_full.py --split validation --method reranked --standardize-answers --embedding-cache-dir artifacts/dataset_retrieval/embeddings --output-dir results/qasper_reranked
```

`run_e2equery.py` also accepts `--method reranked` for QASPER. Its current
HotpotQA QA path uses supplied context rather than retrieval, so that runner
rejects HotpotQA reranking; use `run_retrieval.py` for its retrieval evaluation.

On PACE, after copying the updated files and installing `requirements.txt`:

```sh
mkdir -p logs
sbatch --export=ALL,DATASET=qasper,SPLIT=validation,LIMIT=100 scripts/run_retrieval_experiment.sbatch
```

The job compares all four methods, uses CUDA for the reranker, and writes to
`results/retrieval_qasper_validation_100_<job-id>/`. Set `METHOD=reranked` in
the export list to run only reranking. The first job needs network access to
download the cross-encoder; later jobs reuse the Hugging Face cache.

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
python run_e2equery.py --dataset qasper --split train
```
Run all experiment, e.g.

```sh
bash scripts/run_experiment.sh
```

## 8. Evaluate Results

Run the evaluation scripts for QASPER and HotpotQA:

```sh
bash scripts/evaluate_qasper.sh
bash scripts/evaluate_hotspot.sh
```

Check the scripts for their expected input paths and output formats before running evaluation.

## Related Links

- **QASPER**
  - [GitHub — QASPER LED baseline evaluator](https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py)
- **HotpotQA**
  - [Official website](https://hotpotqa.github.io/)
  - [GitHub repository](https://github.com/hotpotqa/hotpot)
