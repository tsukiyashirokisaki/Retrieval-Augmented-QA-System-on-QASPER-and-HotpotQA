from pathlib import Path
from datasets import load_dataset
import json
from data_preprocessing.load_processed_data import PROCESSED_DIR, load_processed_split
from query.llm_utils import chat, get_qasper_prediction, get_hotpot_prediction
from retrieval.pipeline import RetrievalPipeline
from run_retrieval import prepare_inputs
from tqdm import tqdm
import os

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


def get_qasper_prompts(data, evidence_max_len=250):
    qas = data["qas"]
    prompts = []
    full_evidences = []
    for question in qas["question"]:
        hits = pipeline.search(question, top_k=top_k, method=method,
                                                document_id=data.get("id") if dataset == "qasper" else None,
                                                candidate_k=candidate_k)
        n_evidence = min(top_k, len(hits))
        evidence = "\n".join([f"{i}. " + hits[i]['text'][:evidence_max_len] for i in range(n_evidence)]) 
        full_evidences.append([f"{i}. " + hits[i]['text'] for i in range(n_evidence)])
        
        prompt = f"""Answer the question using only the scientific paper below.
        
Paper title: {data["title"]}

Abstract:
{data["abstract"]}

Evidences:
{evidence}

Question:
{question}

If the paper does not contain enough information, say so.
Answer concisely.

Return valid JSON with exactly these fields:
{{
"predicted_answer": "A concise answer",
"predicted_evidence": [1,3]
}}

Requirements:
- Use only the paper.
- Return Evidence Index.
- Return an empty evidence list if no supporting evidence is found.
- If the question is unanswerable, say so.
- Do not include Markdown fences or text outside the JSON.
"""
        prompts.append(prompt)
    return prompts, full_evidences

def get_hotpot_prompt(data):
    question = data["question"]
    titles = data["context"]["title"]
    sentences = data["context"]["sentences"]

    context = ""
    for title, sents in zip(titles, sentences):
        context += f"\nArticle: {title}\n"
        for sent_id, sentence in enumerate(sents):
            context += f"[{sent_id}] {sentence}\n"

    prompt = f"""Answer the question using only the provided Wikipedia articles.

Question: {question}

Context:
{context}

Return a JSON object with exactly these fields:
- "answer": a concise answer to the question.
- "supporting_facts": a list of [article_title, sentence_id] pairs
  identifying the sentences that support your answer.

Use the exact article titles and zero-based sentence indices from the context.
Include only sentences that support the answer.
Do not use the reference answer or reference supporting facts.
If the context does not contain enough information, say so in the answer
and return an empty supporting_facts list.

Return valid JSON only. Do not include markdown fences.
"""
    return prompt

    

def query_qasper(split="train", out_path="data/qasper/predictions.jsonl"):
    dataset = load_dataset("allenai/qasper", split=split)
    with open(out_path, "w") as f:
        for data in tqdm(dataset):
            prompts, full_evidences = get_qasper_prompts(data)
            for i, (prompt, full_evidence) in enumerate(zip(prompts, full_evidences)):
                question_id = data["qas"]["question_id"][i] # type: ignore
                response = chat(prompt)
                prediction = get_qasper_prediction(question_id, response, full_evidence)
                f.write(json.dumps(prediction) + "\n")

def query_hotpot(split="train", out_path="data/hotpot/predictions.json"):
    predictions = {
        "answer": {},
        "sp": {}
    }
    dataset = load_dataset("hotpotqa/hotpot_qa","fullwiki", split=split)
    for data in dataset:
        prompt = get_hotpot_prompt(data)
        response = chat(prompt)
        prediction = get_hotpot_prediction(data["id"], response) # type: ignore
        predictions["answer"][data["id"]] = prediction["answer"] # type: ignore
        predictions["sp"][data["id"]] = prediction["sp"]     # type: ignore
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
        

if __name__ == "__main__":
    split = "train"
    dataset = "qasper"
    processed_dir = PROCESSED_DIR
    embedding_model = "qwen3-embedding:8b"
    output_dir = Path("artifacts/dataset_retrieval")
    data = load_processed_split(split, dataset, processed_dir)
    chunks, questions = prepare_inputs(data)
    pipeline = RetrievalPipeline(chunks, embedding_model=embedding_model,
                                     cache_dir=str(output_dir / "embeddings"))
    top_k = 5
    method = "bm25"
    candidate_k = 20
    evidence_max_len = 250
    os.makedirs(f"predictions/{dataset}", exist_ok=True)    
                    
    query_qasper("train", f"predictions/{dataset}/{split}.jsonl")
    # query_hotpot("train", "data/hotpot/predictions.json")
    