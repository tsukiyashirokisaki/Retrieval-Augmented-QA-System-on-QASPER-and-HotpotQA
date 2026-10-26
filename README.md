# CS6400-Project

## 1. Installation

Create and activate the Conda environment, then install the project dependencies.

```sh
conda create -n db_project python=3.11 -y
conda activate db_project
pip install -r requirements.txt
```

## 2. Start the LLM Server

Start Ollama with the Qwen3 8B model:

```sh
ollama run qwen3:8b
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
    │   ├── dev/
    │   └── test/
    └── hotpotqa/
        ├── train/
        └── dev/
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

## 5. Process the Evaluation Dataset

Prepare the dataset used by the evaluation pipeline:

```sh
python query/process_dataset_for_eval.py
```

## 6. Run Experiments

Run the experiment script:

```sh
python query/test_dataset.py
```

## 7. Evaluate Results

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
