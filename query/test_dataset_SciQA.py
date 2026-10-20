from datasets import load_dataset

dataset = load_dataset("orkg/SciQA")

print(dataset)
print(dataset["train"][0])