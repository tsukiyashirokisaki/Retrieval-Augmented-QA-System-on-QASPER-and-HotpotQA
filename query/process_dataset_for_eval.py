from datasets import load_dataset
import json
import os

if __name__ == '__main__':
    dataset = load_dataset("allenai/qasper")
    root = "data/QASPER/"
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root,"train.json"), "w") as f:
        json.dump(dataset["train"].to_list(), f, indent=2)
    with open(os.path.join(root,"test.json"), "w") as f:
        json.dump(dataset["test"].to_list(), f, indent=2)
