"""
Extract section names and paragraphs from paper records
"""

from typing import Any

from text_utils import normalize_text


def get_section_name(section: dict[str, Any], index: int) -> str:
    for key in ("section_name", "title", "name", "section"):
        value = section.get(key)

        if normalize_text(value):
            return normalize_text(value)
        
    return f"Section {index + 1}"


def get_paragraphs(section: dict[str, Any]) -> list[str]:
    # QASPER commonly uses {"section_name": ..., "paragraphs": [...]}
    # Keep compatibility with minor schema variations
    raw = section.get("paragraphs")

    if raw is None:
        raw = section.get("text")
    if raw is None:
        raw = section.get("content")

    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    
    return [normalize_text(p) for p in raw if normalize_text(p)]


def parse_sections(full_text: Any) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []

    if isinstance(full_text, list):
        for i, item in enumerate(full_text):
            if not isinstance(item, dict):
                continue

            name = get_section_name(item, i)
            paragraphs = get_paragraphs(item)

            sections.append({
                "section_id": f"section_{i:03d}",
                "section_name": name,
                "paragraphs": paragraphs,
                "section_index": i,
            })

    elif isinstance(full_text, dict):
        # Some exports represent full_text as parallel section_names / paragraphs arrays
        names = full_text.get("section_name") or full_text.get("section_names") or full_text.get("sections") or []
        paras = full_text.get("paragraphs") or []

        if isinstance(names, str):
            names = [names]

        if isinstance(paras, list) and paras and all(isinstance(x, list) for x in paras):
            paragraph_groups = paras
        else:
            paragraph_groups = [paras] if isinstance(paras, list) else []

        if len(paragraph_groups) == 1 and len(names) > 1 and len(paragraph_groups[0]) == len(names):
            # Ambiguous shape: treat each paragraph as its own section only if names align
            paragraph_groups = [[p] for p in paragraph_groups[0]]

        n = max(len(names) if isinstance(names, list) else 0, len(paragraph_groups))
        for i in range(n):
            name = normalize_text(names[i]) if isinstance(names, list) and i < len(names) else f"Section {i + 1}"
            group = paragraph_groups[i] if i < len(paragraph_groups) and isinstance(paragraph_groups[i], list) else []

            sections.append({
                "section_id": f"section_{i:03d}",
                "section_name": name or f"Section {i + 1}",
                "paragraphs": [normalize_text(p) for p in group if normalize_text(p)],
                "section_index": i,
            })

    return sections