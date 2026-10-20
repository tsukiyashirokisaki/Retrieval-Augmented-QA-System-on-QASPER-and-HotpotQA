from datasets import load_dataset
import json
import os

if __name__ == '__main__':
    dataset = load_dataset("allenai/qasper")
    root = "data/QASPER/"
    os.makedirs(root, exist_ok=True)
    for split in dataset.keys():
        with open(os.path.join(root, split + ".json"), "w") as f:
            json.dump(dataset[split].to_list(), f, indent=2)
