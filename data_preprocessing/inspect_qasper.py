
import json
from pathlib import Path
from pprint import pprint

path = Path("data/raw/qasper-train-v0.3.json")

with open(path, encoding="utf-8") as f:
    data = json.load(f)

# Select one paper
paper_id = next(iter(data))
paper = data[paper_id]

print("=" * 60)
print("PAPER")
print("=" * 60)
print("ID:", paper_id)
print("Title:", paper["title"])
print("Abstract type:", type(paper["abstract"]).__name__)
print("Abstract preview:", str(paper["abstract"])[:300])

print("\n" + "=" * 60)
print("FULL TEXT")
print("=" * 60)

full_text = paper["full_text"]
print("Type:", type(full_text).__name__)

if isinstance(full_text, list):
    print("Number of sections:", len(full_text))
    for i, section in enumerate(full_text[:3]):
        print(f"\nSection {i}:")
        pprint(section, width=100, sort_dicts=False)

elif isinstance(full_text, dict):
    print("Keys:", full_text.keys())
    pprint(full_text, width=100, sort_dicts=False)

print("\n" + "=" * 60)
print("QUESTIONS AND ANSWERS")
print("=" * 60)

qas = paper["qas"]
print("Type:", type(qas).__name__)

if isinstance(qas, list):
    print("Number of questions:", len(qas))
    if qas:
        pprint(qas[0], width=100, sort_dicts=False)

elif isinstance(qas, dict):
    print("Keys:", qas.keys())
    pprint(qas, width=100, sort_dicts=False)

print("\n" + "=" * 60)
print("FIGURES AND TABLES")
print("=" * 60)

figures = paper.get("figures_and_tables", [])
print("Type:", type(figures).__name__)
print("Count:", len(figures) if isinstance(figures, list) else "N/A")

if isinstance(figures, list) and figures:
    pprint(figures[0], width=100, sort_dicts=False)
