from datasets import load_dataset
import json
import os
def process_qasper():
    dataset = load_dataset("allenai/qasper")
    root = "data/qasper/"
    os.makedirs(root, exist_ok=True)
    for split in dataset.keys():
        with open(os.path.join(root, split + ".json"), "w") as f:
            json.dump(dataset[split].to_list(), f, indent=2)
    
def process_hotpot():
    dataset = load_dataset("hotpotqa/hotpot_qa","fullwiki")
    root = "data/hotpot/"
    os.makedirs(root, exist_ok=True)
    for split in dataset.keys():
        gold = []
        for item in dataset[split]:
            question_id = item["id"]
            sf = item["supporting_facts"]

            supporting_facts = [
                [title, sent_id]
                for title, sent_id in zip(sf["title"], sf["sent_id"])
            ]

            gold.append({
                "_id": question_id,
                "answer": item["answer"],
                "supporting_facts": supporting_facts
            })
        
        with open(os.path.join(root, split + ".json"), "w") as f:
            json.dump(gold, f, indent=2)


if __name__ == '__main__':
    process_qasper()
    process_hotpot()