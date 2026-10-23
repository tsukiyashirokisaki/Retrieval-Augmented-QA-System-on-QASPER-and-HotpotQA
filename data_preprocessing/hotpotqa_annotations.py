"""
Question parsing and sentence-level supporting-fact to chunk mapping
"""

from text_utils import normalize_text, normalize_for_match


def parse_hotpot_questions(records):
    rows = []

    for record in records:
        qa_id = str(record.get("_id", record.get("id", "")))
        question = normalize_text(record.get("question", ""))

        if not qa_id or not question:
            continue

        rows.append({
            "question_id": qa_id,
            "question": question,
            "answer": normalize_text(record.get("answer", "")),
            "question_type": record.get("type"),
            "difficulty": record.get("level"),
            "supporting_facts": [
                {"title": str(title), "sent_id": int(sent_id)}
                for title, sent_id in record.get("supporting_facts", [])
            ],
        })

    return rows


def _chunk_ids(value):
    if value is None:
        return []
    
    if isinstance(value, str):
        return [value]
    
    if isinstance(value, dict):
        for key in ("chunk_ids", "chunks", "chunk_id", "id"):
            if key in value:
                return _chunk_ids(value[key])
        return []
    
    if isinstance(value, (list, tuple, set)):
        out = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                candidate = item.get("chunk_id", item.get("id"))

                if candidate is not None:
                    out.append(str(candidate))

        return out
    
    return []


def map_hotpot_supporting_facts(records, paragraph_to_chunks, title_to_section_id):
    """Map each [title, sent_id] label using the original context sentence index"""

    evidence_rows = []
    total = mapped_count = missing_title = missing_sentence = 0

    normalized_title_to_section = {
        normalize_for_match(title): section_id
        for title, section_id in title_to_section_id.items()
    }

    for record in records:
        qa_id = str(record.get("_id", record.get("id", "")))

        context_by_title = {
            normalize_for_match(title): sentences
            for title, sentences in record.get("context", [])
        }

        mapped, unmapped = [], []

        for title, sent_id in record.get("supporting_facts", []):
            total += 1
            title = str(title)

            try:
                sent_id = int(sent_id)
            except (TypeError, ValueError):
                unmapped.append({"title": title, "sent_id": sent_id, "reason": "invalid_sent_id"})
                continue

            section_id = title_to_section_id.get(title)

            if section_id is None:
                section_id = normalized_title_to_section.get(normalize_for_match(title))

            if section_id is None:
                missing_title += 1
                unmapped.append({"title": title, "sent_id": sent_id, "reason": "title_not_in_context"})
                continue

            sentences = context_by_title.get(normalize_for_match(title))

            if sentences is None or sent_id < 0 or sent_id >= len(sentences):
                missing_sentence += 1
                unmapped.append({"title": title, "sent_id": sent_id, "reason": "sentence_index_out_of_range"})
                continue

            sentence = normalize_text(sentences[sent_id])
            key = f"{section_id}||{normalize_for_match(sentence)}"
            ids = _chunk_ids(paragraph_to_chunks.get(key))

            if not ids:
                unmapped.append({"title": title, "sent_id": sent_id, "reason": "sentence_not_mapped_to_chunk"})
                continue

            mapped_count += 1
            mapped.extend({"title": title, "sent_id": sent_id, "chunk_id": cid} for cid in ids)

        seen, unique = set(), []

        for item in mapped:
            key = (item["title"], item["sent_id"], item["chunk_id"])

            if key not in seen:
                seen.add(key)
                unique.append(item)
                
        evidence_rows.append({
            "question_id": qa_id,
            "supporting_facts": unique,
            "evidence_chunk_ids": sorted({x["chunk_id"] for x in unique}),
            "unmapped_supporting_facts": unmapped,
        })

    return evidence_rows, {
        "supporting_facts_total": total,
        "supporting_facts_mapped": mapped_count,
        "supporting_facts_unmapped": total - mapped_count,
        "supporting_fact_titles_missing": missing_title,
        "supporting_fact_sentence_indices_missing": missing_sentence,
    }
