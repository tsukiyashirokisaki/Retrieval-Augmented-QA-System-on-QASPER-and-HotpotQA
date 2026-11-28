"""Dataset-specific answer prompts shared by the experiment runners.

Prompt construction is kept separate from retrieval, model calls and scoring.
"""


def get_qasper_prompt(data, question, evidence_texts, evidence_max_len=250,
                      standardize_answers=False):
    """Format retrieved passages; evidence indices refer to evidence_texts."""
    evidence = "\n".join(
        f"{index}. {text[:evidence_max_len]}"
        for index, text in enumerate(evidence_texts)
    )
    prompt = f"""Answer the question using only the scientific paper below.
{chr(32) * 8}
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
    if standardize_answers:
        prompt = prompt.replace(
            "If the paper does not contain enough information, say so.",
            'If the provided evidence is insufficient, set predicted_answer to exactly "Unanswerable" and predicted_evidence to [].'
        ).replace(
            "- If the question is unanswerable, say so.",
            '- If the provided evidence is insufficient, return exactly "Unanswerable" with an empty evidence list.\n'
            '- For yes/no questions with sufficient evidence, return exactly "Yes" or "No" as predicted_answer.\n'
            '- For other answerable questions, provide a concise answer and supporting evidence indices.'
        )
    return prompt


def get_hotpot_prompt(data, pipeline, args):
    question = data["question"]
    titles = data["context"]["title"]
    sentences = data["context"]["sentences"]

    context = ""
    for title, sents in zip(titles, sentences):
        context += f"\nArticle: {title}\n"
        for sent_id, sentence in enumerate(sents):
            context += f"[{sent_id}] {sentence}\n"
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
- "supporting_facts": a list of [article_title, sentence_id] pairs e.g. [[
        "World Summit of Nobel Peace Laureates",
        0
      ]]
  identifying the sentences that support your answer, do not inlcude the json key "article_title" and "sentence_id"
Use the exact article titles and zero-based sentence indices from the context.
Include only sentences that support the answer.
Do not use the reference answer or reference supporting facts.
If the context does not contain enough information, say so in the answer
and return an empty supporting_facts list.
Return valid JSON only. Do not include markdown fences.
"""
    return prompt
