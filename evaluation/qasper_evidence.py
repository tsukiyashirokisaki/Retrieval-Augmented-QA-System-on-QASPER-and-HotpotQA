"""Project selected QASPER chunks to paragraph units for evidence evaluation.

Projection does not look at the gold labels. Full source paragraphs present in
the selected text are predictions; partial windows remain distinct unmatched
predictions. Gold fragments map to a paragraph only when the normalized fragment
is at least 20 characters and identifies one unique paragraph in that paper.
"""
from collections import defaultdict

from data_preprocessing.text_utils import normalize_text


class ParagraphCorpus:
    def __init__(self, chunks):
        self.by_chunk = defaultdict(list)
        self.paragraphs = defaultdict(set)
        for chunk in chunks:
            doc = str(chunk["doc_id"])
            self.by_chunk[(doc, chunk["text"])].append(chunk)
            for ref in chunk.get("source_paragraphs", []):
                paragraph = normalize_text(ref.get("paragraph_text"))
                if paragraph:
                    self.paragraphs[doc].add(paragraph)

    def project(self, doc_id, selected_texts):
        """Return predicted evidence units and a diagnostic count of partials."""
        doc = str(doc_id)
        sources = {}
        for text in selected_texts:
            matches = self.by_chunk.get((doc, text), [])
            if not matches:
                raise ValueError(f"Selected chunk maps to no chunks in document {doc}")
            if len(matches) > 1:
                # Predictions retain text but not chunk IDs. Identical text can
                # safely represent multiple chunks only when every candidate
                # projects to exactly the same paragraph evidence units.
                signatures = []
                for candidate in matches:
                    refs = candidate.get("source_paragraphs", [])
                    if not refs:
                        raise ValueError(f"Chunk lacks source paragraphs: {candidate['chunk_id']}")
                    visible = normalize_text(candidate["text"])
                    units = set()
                    for ref in refs:
                        paragraph = normalize_text(ref.get("paragraph_text"))
                        if not paragraph:
                            raise ValueError(f"Empty source paragraph: {candidate['chunk_id']}")
                        if paragraph in visible:
                            units.add(("paragraph", paragraph))
                        else:
                            units.add(("partial", doc, str(candidate["section_id"]), ref["paragraph_index"]))
                    signatures.append(frozenset(units))
                if len(set(signatures)) != 1:
                    raise ValueError(f"Identical chunk text has ambiguous paragraph provenance in document {doc}")
            chunk = matches[0]
            refs = chunk.get("source_paragraphs", [])
            if not refs:
                raise ValueError(f"Chunk lacks source paragraphs: {chunk['chunk_id']}")
            visible = normalize_text(chunk["text"])
            for ref in refs:
                paragraph = normalize_text(ref.get("paragraph_text"))
                if not paragraph:
                    raise ValueError(f"Empty source paragraph: {chunk['chunk_id']}")
                key = (doc, str(chunk["section_id"]), ref["paragraph_index"])
                if key in sources and sources[key][0] != paragraph:
                    raise ValueError(f"Conflicting paragraph metadata: {key}")
                full = paragraph in visible
                sources[key] = (paragraph, full or sources.get(key, (None, False))[1])
        units = set()
        partials = 0
        for key, (paragraph, full) in sources.items():
            if full:
                units.add(("paragraph", paragraph))
            else:
                # Keep partially visible parents as unmatched predictions rather
                # than granting credit for text outside the selected window.
                units.add(("partial", *key))
                partials += 1
        return units, partials

    def gold_units(self, doc_id, evidence):
        """Map each annotation without dropping unmappable evidence."""
        paragraphs = self.paragraphs[str(doc_id)]
        units, statuses = set(), defaultdict(int)
        for item in evidence:
            normalized = normalize_text(item)
            if not normalized:
                # Retain an unusual blank gold item as unmatched, not empty gold.
                units.add(("unmapped", ""))
                statuses["empty_annotation"] += 1
            elif "FLOAT SELECTED" in normalized:
                units.add(("unmapped", normalized))
                statuses["figure_or_table"] += 1
            elif normalized in paragraphs:
                units.add(("paragraph", normalized))
                statuses["exact_paragraph"] += 1
            else:
                matches = [p for p in paragraphs if len(normalized) >= 20 and normalized in p]
                if len(matches) == 1:
                    units.add(("paragraph", matches[0]))
                    statuses["unique_fragment"] += 1
                else:
                    units.add(("unmapped", normalized))
                    statuses["ambiguous_fragment" if len(matches) > 1 else "unmatched_text"] += 1
        return units, dict(statuses)


def set_f1(predicted, gold):
    if not predicted and not gold:
        return 1.0
    if not predicted or not gold:
        return 0.0
    overlap = len(predicted & gold)
    return 2.0 * overlap / (len(predicted) + len(gold))


def best_reference_f1(predicted, references):
    if not references:
        raise ValueError("A question must have at least one reference")
    return max(set_f1(predicted, reference) for reference in references)
