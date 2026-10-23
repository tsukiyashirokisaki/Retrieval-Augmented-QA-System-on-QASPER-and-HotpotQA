"""
Parse questions, answers, and map evidence to chunks

1. Extracts answer payloads from different QASPER annotation formats.
2. Converts each paper's questions and answers into a consistent structure.
3. Matches evidence text to the chunks containing the corresponding paragraphs.
4. Tracks how many evidence items were successfully matched.
"""

from typing import Any

from text_utils import normalize_text, normalize_for_match

def extract_answer_payload(answer_record: Any) -> list[tuple[dict[str, Any], str | None]]:
    """Support official nested QASPER answer annotations and flatter exports"""
    if not isinstance(answer_record, dict):
        return []
    
    annotation_ids = answer_record.get("annotation_id")
    payload = answer_record.get("answer")

    if isinstance(annotation_ids, list):
        ids = annotation_ids
    elif annotation_ids is not None:
        ids = [annotation_ids]
    else:
        ids = []

    if isinstance(payload, dict):
        payloads = [payload]
    elif isinstance(payload, list):
        payloads = payload
    else:
        payloads = []

    results = []
    for i, item in enumerate(payloads):
        if not isinstance(item, dict):
            continue

        annotation_id = ids[i] if i < len(ids) else None
        results.append((item, str(annotation_id) if annotation_id is not None else None))

    return results


def parse_questions(paper: dict[str, Any], doc_id: str) -> list[dict[str, Any]]:
    records = paper.get("qas") or paper.get("questions") or []

    # Normalize different QASPER export formats to a list of question records
    if isinstance(records, dict):
        question_values = records.get("question")
        if isinstance(question_values, list):
            count = len(question_values)
            normalized_records = []

            for i in range(count):
                item = {}
                for key, value in records.items():
                    if isinstance(value, list) and len(value) == count:
                        item[key] = value[i]
                    else:
                        item[key] = value
                normalized_records.append(item)

            records = normalized_records

        # Alternative format: dictionary keyed by question ID
        elif records and all(isinstance(v, dict) for v in records.values()):
            records = [
                {"question_id": key, **value}
                for key, value in records.items()
            ]
        else:
            records = []

    if not isinstance(records, list):
        return []
    
    output: list[dict[str, Any]] = []

    # Each question
    for q_index, q in enumerate(records):
        if not isinstance(q, dict):
            continue

        question = normalize_text(q.get("question") or q.get("query"))

        if not question:
            continue

        qid = normalize_text(q.get("question_id") or q.get("id")) or f"{doc_id}::q{q_index:04d}"
        raw_answers = q.get("answers") or []

        if isinstance(raw_answers, dict):
            raw_answers = [raw_answers]

        answers = []

        for a_index, raw_answer in enumerate(raw_answers if isinstance(raw_answers, list) else []):
            payloads = extract_answer_payload(raw_answer)

            for payload, annotation_id in payloads:
                spans = payload.get("extractive_spans") or []
                evidence = payload.get("evidence") or []
                highlights = payload.get("highlighted_evidence") or []

                if isinstance(spans, str):
                    spans = [spans]
                if isinstance(evidence, str):
                    evidence = [evidence]
                if isinstance(highlights, str):
                    highlights = [highlights]

                answers.append({
                    "annotation_id": annotation_id,
                    "unanswerable": bool(payload.get("unanswerable", False)),
                    "yes_no": payload.get("yes_no"),
                    "extractive_spans": [normalize_text(x) for x in spans if normalize_text(x)],
                    "free_form_answer": normalize_text(payload.get("free_form_answer")),
                    "evidence": [normalize_text(x) for x in evidence if normalize_text(x)],
                    "highlighted_evidence": [normalize_text(x) for x in highlights if normalize_text(x)],
                    "answer_record_index": a_index,
                })

        output.append({
            "question_id": qid,
            "doc_id": doc_id,
            "question": question,
            "answers": answers,
        })

    return output


def map_evidence(
    questions: list[dict[str, Any]],
    doc_id: str,
    paragraph_to_chunks: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], int, int]:
    mapping_rows: list[dict[str, Any]] = []
    evidence_total = 0
    evidence_matched = 0

    for q in questions:
        for answer in q["answers"]:
            evidence_items = answer["evidence"] + answer["highlighted_evidence"]
            seen: set[str] = set()

            for evidence_text in evidence_items:
                key_text = normalize_for_match(evidence_text)

                if not key_text or key_text in seen:
                    continue

                seen.add(key_text)
                evidence_total += 1

                # First exact match across any section. Exact section matching is impossible for many QASPER annotations, which store evidence as text
                matches: list[str] = []
                for compound_key, chunk_ids in paragraph_to_chunks.items():
                    _, paragraph_key = compound_key.split("||", 1)

                    if key_text == paragraph_key:
                        matches.extend(chunk_ids)

                match_type = "exact_paragraph"
                if not matches:
                    # A few annotations are fragments of source paragraphs
                    for compound_key, chunk_ids in paragraph_to_chunks.items():
                        _, paragraph_key = compound_key.split("||", 1)

                        if key_text and (key_text in paragraph_key or paragraph_key in key_text):
                            matches.extend(chunk_ids)

                    match_type = "substring"

                matches = list(dict.fromkeys(matches))
                if matches:
                    evidence_matched += 1

                mapping_rows.append({
                    "doc_id": doc_id,
                    "question_id": q["question_id"],
                    "annotation_id": answer["annotation_id"],
                    "evidence_text": evidence_text,
                    "matched_chunk_ids": matches,
                    "match_type": match_type if matches else "unmatched",
                    "is_matched": bool(matches),
                })

    return mapping_rows, evidence_total, evidence_matched
