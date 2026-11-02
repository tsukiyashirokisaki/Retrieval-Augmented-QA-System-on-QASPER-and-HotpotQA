from pathlib import Path
from datasets import load_dataset
import json
from data_preprocessing.load_processed_data import PROCESSED_DIR, load_processed_split
from query.llm_utils import chat, get_qasper_prediction, get_hotpot_prediction
from retrieval.pipeline import RetrievalPipeline
from run_retrieval import prepare_inputs
from tqdm import tqdm
import os
import argparse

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


def get_qasper_prompts(args, data, pipeline, evidence_max_len=250):
    qas = data["qas"]
    prompts = []
    full_evidences = []
    for question in qas["question"]:
        hits = pipeline.search(question, top_k=args.top_k, method=args.method,
                                                document_id=data.get("id"),
                                                candidate_k=args.candidate_k)
        n_evidence = min(args.top_k, len(hits))
        evidence = "\n".join([f"{i}. " + hits[i]['text'][:evidence_max_len] for i in range(n_evidence)]) 
        full_evidences.append([hits[i]['text'] for i in range(n_evidence)])
        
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

def get_hotpot_prompt(data, pipeline, args):
    question = data["question"]

    # Retrieve evidence using the selected retrieval method
    hits = pipeline.search(
        question,
        top_k=args.top_k,
        method=args.method,
        candidate_k=args.candidate_k
    )

    evidence = []

    for i, hit in enumerate(hits):
        title = hit.get("title", "Unknown article")
        text = hit.get("text", "")

        evidence.append(
            f"[Evidence {i}]\n"
            f"Article: {title}\n"
            f"Text: {text}"
        )

    context = "\n\n".join(evidence)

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

    

def query_qasper(args, pipeline, out_path="data/qasper/predictions.jsonl"):
    dataset = load_dataset("allenai/qasper", split=args.split)
    with open(out_path, "w") as f:
        for data in tqdm(dataset):
            prompts, full_evidences = get_qasper_prompts(args, data, pipeline)
            for i, (prompt, full_evidence) in enumerate(zip(prompts, full_evidences)):
                question_id = data["qas"]["question_id"][i] # type: ignore
                response = chat(prompt, args.model)
                prediction = get_qasper_prediction(question_id, response, full_evidence)
                f.write(json.dumps(prediction) + "\n")


def query_hotpot(args, pipeline, out_path="data/hotpot/predictions.json"):
    """
    Resumable HotpotQA evaluation.

    - Saves every successful prediction to a JSONL checkpoint.
    - Skips completed examples when restarted.
    - Displays progress and estimated remaining time.
    - Writes the final predictions in the original dictionary format.
    """

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "fullwiki",
        split=args.split
    )

    # Separate checkpoint file: one completed example per line
    checkpoint_path = out_path + ".progress.jsonl"

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    predictions = {
        "answer": {},
        "sp": {}
    }

    completed_ids = set()

    # Load previously completed predictions
    if os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")

        with open(checkpoint_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    example_id = item["id"]

                    predictions["answer"][example_id] = item["answer"]
                    predictions["sp"][example_id] = item["sp"]
                    completed_ids.add(example_id)

                except (json.JSONDecodeError, KeyError) as e:
                    print(f"Skipping invalid checkpoint line: {e}")

    print(f"Total examples: {len(dataset)}")
    print(f"Already completed: {len(completed_ids)}")
    print(f"Remaining: {len(dataset) - len(completed_ids)}")

    # Append new predictions instead of overwriting the checkpoint.
    with open(checkpoint_path, "a", encoding="utf-8") as checkpoint:

        with tqdm(
            dataset,
            total=len(dataset),
            initial=len(completed_ids),
            desc="HotpotQA evaluation",
            unit="example"
        ) as pbar:

            for data in pbar:

                example_id = data["id"]

                # Skip examples completed in a previous run
                if example_id in completed_ids:
                    continue

                try:
                    prompt = get_hotpot_prompt(data, pipeline, args)

                    response = chat(prompt, args.model)

                    prediction = get_hotpot_prediction(example_id, response)

                    answer = prediction["answer"]
                    supporting_facts = prediction["sp"]

                    # Save immediately
                    record = {
                        "id": example_id,
                        "answer": answer,
                        "sp": supporting_facts
                    }

                    checkpoint.write(json.dumps(record, ensure_ascii=False) + "\n")
                    checkpoint.flush()

                    # Only mark completed after the checkpoint is written
                    predictions["answer"][example_id] = answer
                    predictions["sp"][example_id] = supporting_facts
                    completed_ids.add(example_id)

                except Exception as e:
                    print(f"\nFailed example {example_id}: {e}")
                    print("It will be retried when the script is restarted.")

                pbar.set_postfix(
                    completed=len(completed_ids),
                    remaining=len(dataset) - len(completed_ids)
                )

    # Save final predictions in the original format
    temp_path = out_path + ".tmp"

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(
            predictions,
            f,
            indent=2,
            ensure_ascii=False
        )

    os.replace(temp_path, out_path)

    print("\nEvaluation finished!")
    print(f"Completed predictions: {len(completed_ids)}")
    print(f"Final predictions saved to: {out_path}")
    print(f"Checkpoint saved to: {checkpoint_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run dataset retrieval pipeline.")

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["qasper", "hotpot"],
        help="Dataset to evaluate."
    )
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["train", "validation", "test"],
        help="Dataset split."
    )
    parser.add_argument("--embedding-model", type=str, default="qwen3-embedding:8b")
    parser.add_argument("--model", type=str, default="gemma4:e4b")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--method", type=str, default="bm25",
                        choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--evidence-max-len", type=int, default=250)

    return parser.parse_args()


def main():
    args = parse_args()

    processed_dir = PROCESSED_DIR

    output_dir = Path("artifacts/dataset_retrieval")
    data = load_processed_split(args.split, args.dataset, processed_dir)
    chunks, _ = prepare_inputs(data)

    pipeline = RetrievalPipeline(
        chunks,
        embedding_model=args.embedding_model,
        cache_dir=str(output_dir / "embeddings")
    )

    os.makedirs(f"predictions/{args.dataset}", exist_ok=True)

    query_fn = query_qasper if args.dataset == "qasper" else query_hotpot
    query_fn(
        args,
        pipeline,
        f"predictions/{args.dataset}/{args.split}_{args.method}.jsonl"
    )


if __name__ == "__main__":
    main()
    