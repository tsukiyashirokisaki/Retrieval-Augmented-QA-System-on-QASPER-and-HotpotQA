
from datasets import load_dataset
import ollama

# Load QASPER
dataset = load_dataset("allenai/qasper")

# Select a paper from the training split
example = dataset["train"][0]

title = example["title"]
abstract = example["abstract"]
full_text = example["full_text"]
qas = example["qas"]

# Extract the first question
question = qas["question"][0]

# Build paper context from sections and paragraphs
sections = []
for section_name, paragraphs in zip(
    full_text["section_name"],
    full_text["paragraphs"]
):
    section_text = "\n".join(
        paragraph for paragraph in paragraphs
        if paragraph
    )
    sections.append(f"{section_name}\n{section_text}")

paper_text = "\n\n".join(sections)

# Limit context for a simple initial test
paper_context = paper_text[:20000]

prompt = f"""Answer the question using only the scientific paper below.

Paper title: {title}

Abstract:
{abstract}

Paper text:
{paper_context}

Question:
{question}

If the paper does not contain enough information, say so.
Answer concisely.

 /no_think
"""

response = ollama.chat(
    model="qwen3:8b",
    messages=[
        {"role": "user", "content": prompt}
    ],
    options={"temperature": 0},
)

print("\nPaper:", title)
print("\nQuestion:", question)
print("\nModel answer:")
print(response["message"]["content"])
