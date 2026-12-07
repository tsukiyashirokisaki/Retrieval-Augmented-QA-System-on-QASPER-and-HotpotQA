"""Connect retrieval results to the shared QASPER prompt builder."""
from query.prompts import get_qasper_prompt


def get_qasper_prompts(args, data, pipeline, evidence_max_len=None):
    """Return prompts and full evidence texts in the dataset question order."""
    prompts, full_evidences = [], []
    for question in data["qas"]["question"]:
        hits = pipeline.search(
            question, top_k=args.top_k, method=args.method,
            document_id=data.get("id"), candidate_k=args.candidate_k,
        )
        evidence_texts = [hit["text"] for hit in hits[:args.top_k]]
        full_evidences.append(evidence_texts)
        prompts.append(get_qasper_prompt(
            data, question, evidence_texts, evidence_max_len=evidence_max_len,
            standardize_answers=getattr(args, "standardize_answers", False),
        ))
    return prompts, full_evidences
