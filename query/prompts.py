"""Dataset-specific answer prompts shared by the experiment runners.

Prompt construction is kept separate from retrieval, model calls and scoring.
"""

from data_preprocessing.text_utils import normalize_for_match

def get_qasper_prompt(data, question, evidence_texts, evidence_max_len=None,
                      standardize_answers=False):
    """Format full retrieved passages by default; indices refer to evidence_texts."""
    evidence = "\n".join(
        f"{index}. {text if evidence_max_len is None else text[:evidence_max_len]}"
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


def _hotpot_retrieved_sentences(data, hits):
    """Return retrieved source sentences with their original context coordinates."""
    
    title_sentences = {}
    for title, sentences in zip(data["context"]["title"], data["context"]["sentences"]):
        title_sentences[normalize_for_match(title)] = {}
        for index, sentence in enumerate(sentences):
            title_sentences[normalize_for_match(title)].setdefault(
                normalize_for_match(sentence), []).append(index)

    rows = []
    for hit in hits:
        title = str(hit.get("title", "Unknown article"))
        refs = hit.get("source_paragraphs") or []
        # Hotpot chunks preserve each source sentence as an individual paragraph.
        # Keep a fallback for older/prebuilt chunks without provenance metadata.
        source_sentences = [ref.get("paragraph_text", "") for ref in refs if ref.get("paragraph_text")]
        if not source_sentences and hit.get("text"):
            source_sentences = [part.strip() for part in hit["text"].splitlines() if part.strip()]
        for sentence in source_sentences:
            indices = title_sentences.get(normalize_for_match(title), {}).get(
                normalize_for_match(sentence), [])
            for index in indices:
                rows.append((title, index, sentence))
    # A source sentence can occur in overlapping chunks; list it only once.
    return list(dict.fromkeys(rows))


def get_hotpot_prompt(data, pipeline, args, return_evidence_map=False,
                      retrieval_query=None, prior_evidence=None):
    question = data["question"]
    # Later hops search for the missing fact, while retaining earlier-hop evidence.
    hits = pipeline.search(
        retrieval_query or question,
        top_k=args.top_k,
        method=args.method,
        candidate_k=args.candidate_k
    )

    evidence_map = list(dict.fromkeys([*(prior_evidence or []),
                                       *_hotpot_retrieved_sentences(data, hits)]))
    evidence = [
        f"[Evidence {i}] Article: {title} | Original sentence index: {sent_id}\n{sentence}"
        for i, (title, sent_id, sentence) in enumerate(evidence_map)
    ]

    context = "\n\n".join(evidence)

    prompt = f"""Answer the question using only the provided Wikipedia articles.
Question: {question}
Context:
{context}

Return a JSON object with exactly two fields:
{{
  "answer": "string",
  "evidence_ids": [0, 2]
}}

STRICT FORMATTING RULES:
Select supporting evidence only by its Evidence ID. Return each ID at most once.
Do not invent IDs. Return an empty evidence_ids array if no retrieved sentence supports the answer.
The application will convert selected IDs to the original article title and sentence index.
Return only valid JSON, with no Markdown fences or extra text.
"""
    return (prompt, evidence_map) if return_evidence_map else prompt
