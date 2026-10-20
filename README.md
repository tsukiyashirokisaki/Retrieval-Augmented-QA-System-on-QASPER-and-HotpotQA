# CS6400-Project
1. Installation
```sh
conda create -n db_project python=3.11 -y
conda activate db_project
pip install -r requirements.txt
```
2. LLM serve
```sh
ollama run qwen3:8b
```
3. Process Dataset
```sh
python query/process_dataset_for_eval.py
```