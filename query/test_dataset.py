from datasets import load_dataset
import json
import os
from llm_utils import chat, get_qasper_prediction

def get_qasper_context(full_text):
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
    paper_context = paper_text[:200]
    return paper_context


def get_qasper_prompts(data):
    qas = data["qas"]
    context = get_qasper_context(data["full_text"])
    prompts = []
    for ques in qas["question"]:
        prompt = f"""Answer the question using only the scientific paper below.
        
                Paper title: {data["title"]}
        
                Abstract:
                {data["abstract"]}
        
                Paper context:
                {context}
        
                Question:
                {ques}
        
                If the paper does not contain enough information, say so.
                Answer concisely.

                Return valid JSON with exactly these fields:
                {{
                "predicted_answer": "A concise answer",
                "predicted_evidence": [
                    "Exact supporting text copied from the paper1",
                    "Exact supporting text copied from the paper2"
                ]
                }}

                Requirements:
                - Use only the paper.
                - Copy evidence verbatim.
                - Return an empty evidence list if no supporting evidence is found.
                - If the question is unanswerable, say so.
                - Do not include Markdown fences or text outside the JSON.

                /no_think
                """
        prompts.append(prompt)
    return prompts


if __name__ == "__main__":
    dataset = load_dataset("allenai/qasper", split="train")
    with open("data/QASPER/predictions.jsonl", "w") as f:
        for data in dataset:
            prompts = get_qasper_prompts(data)
            for i, prompt in enumerate(prompts):
                question_id = data["qas"]["question_id"][i]
                response = chat(prompt)
                prediction = get_qasper_prediction(question_id, response)
                f.write(json.dumps(prediction) + "\n")