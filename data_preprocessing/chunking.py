"""
Count tokens, split long paragraphs, build chunks and paragraph mappings

1. Counts tokens using the selected tokenizer.
2. Splits oversized paragraphs into overlapping windows.
3. Combines smaller paragraphs into chunks.
4. Stores metadata for each chunk.
5. Maps original paragraphs to the chunks containing them.
"""

from typing import Any

from config import TARGET_TOKENS, MAX_TOKENS, OVERLAP_TOKENS
from text_utils import normalize_text, normalize_for_match

def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.tokenize(text))


def split_long_paragraph(tokenizer, paragraph: str, overlap: int = OVERLAP_TOKENS) -> list[str]:
    """Split a paragraph into overlapping token windows."""

    tokens = tokenizer.tokenize(paragraph)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    # Check the actual encoded length, including special tokens
    if len(token_ids) + tokenizer.num_special_tokens_to_add(pair=False) <= MAX_TOKENS:
        return [paragraph]

    # Reserve room for special tokens in each window
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    window_size = MAX_TOKENS - special_tokens

    if window_size <= 0:
        raise ValueError("MAX_TOKENS must exceed the number of special tokens.")

    step = max(1, window_size - max(0, overlap))
    windows: list[str] = []

    for start in range(0, len(token_ids), step):
        piece_ids = token_ids[start:start + window_size]

        # No more tokens
        if not piece_ids:
            break

        piece = tokenizer.decode(piece_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()

        # Ensure decoding and retokenization don't exceed the limit
        while piece:
            actual_ids = tokenizer(piece, add_special_tokens=True, truncation=False)["input_ids"]

            if len(actual_ids) <= MAX_TOKENS:
                break

            piece_ids = piece_ids[:-1]
            if not piece_ids:
                piece = ""
                break

            piece = tokenizer.decode(piece_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()

        piece = normalize_text(piece)

        if piece:
            windows.append(piece)

        # Reached the end of the window
        if start + window_size >= len(token_ids):
            break

    return windows


def build_chunks(
    tokenizer,
    doc_id: str,
    title: str,
    abstract: str,
    sections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Return chunks and a paragraph-key -> chunk IDs index for evidence mapping"""

    chunks: list[dict[str, Any]] = []
    paragraph_to_chunks: dict[str, list[str]] = {}

    all_sections: list[dict[str, Any]] = []

    # Abstract has its own section
    if abstract:
        all_sections.append({
            "section_id": "abstract",
            "section_name": "Abstract",
            "paragraphs": [abstract],
            "section_index": -1,
            "source_type": "abstract",
        })

    # Full-text sections
    for sec in sections:
        sec = dict(sec)
        sec["source_type"] = "full_text"
        all_sections.append(sec)

    for sec in all_sections:
        section_id = sec["section_id"]
        section_name = sec["section_name"]
        source_type = sec.get("source_type", "full_text")
        paragraphs = sec["paragraphs"]

        # Buffer normal paragraphs together
        # Oversized paragraphs become their own overlapping windows so no chunk exceeds MAX_TOKENS (except tokenizer quirks)
        buffer_parts: list[str] = []
        buffer_refs: list[tuple[int, str]] = []
        buffer_tokens = 0
        section_chunk_idx = 0

        # Turn the buffered paragraphs into a chunk and reset the buffer
        def flush_buffer() -> None:
            nonlocal buffer_parts, buffer_refs, buffer_tokens, section_chunk_idx
            if not buffer_parts:
                return
            
            text = "\n\n".join(buffer_parts).strip()
            cid = f"{doc_id}::{section_id}::{section_chunk_idx:04d}"
            refs = [{"paragraph_index": pi, "paragraph_text": ptxt} for pi, ptxt in buffer_refs]
            
            chunks.append({
                "chunk_id": cid,
                "doc_id": doc_id,
                "title": title,

                "section_id": section_id,
                "section_name": section_name,
                "section_index": sec.get("section_index", -1),

                "chunk_index": section_chunk_idx,
                "source_type": source_type,

                "paragraph_start": min((r["paragraph_index"] for r in refs), default=-1),
                "paragraph_end": max((r["paragraph_index"] for r in refs), default=-1),
                
                "text": text,
                "token_count": token_count(tokenizer, text),
                "source_paragraphs": refs,
            })

            # Map every original paragraph to this chunk
            for ref in refs:
                key = normalize_for_match(ref["paragraph_text"])

                if key:
                    paragraph_to_chunks.setdefault(f"{section_id}||{key}", []).append(cid)

            section_chunk_idx += 1
            buffer_parts, buffer_refs, buffer_tokens = [], [], 0

        # Process the paragraphs in their original order
        for paragraph_index, paragraph in enumerate(paragraphs):
            if not paragraph:
                continue

            n_tokens = token_count(tokenizer, paragraph)

            if n_tokens > MAX_TOKENS:
                flush_buffer()
                windows = split_long_paragraph(tokenizer, paragraph)

                # Store each window as a separate chunk
                for window_index, window in enumerate(windows):
                    cid = f"{doc_id}::{section_id}::{section_chunk_idx:04d}"

                    chunks.append({
                        "chunk_id": cid,
                        "doc_id": doc_id,
                        "title": title,
                        "section_id": section_id,
                        "section_name": section_name,
                        "section_index": sec.get("section_index", -1),
                        "chunk_index": section_chunk_idx,
                        "source_type": source_type,

                        "paragraph_start": paragraph_index,
                        "paragraph_end": paragraph_index,
                        "paragraph_window_index": window_index,

                        "text": window,
                        "token_count": token_count(tokenizer, window),

                        "source_paragraphs": [{
                            "paragraph_index": paragraph_index,
                            "paragraph_text": paragraph,
                            "window_index": window_index,
                        }],
                    })

                    key = normalize_for_match(paragraph)

                    if key:
                        paragraph_to_chunks.setdefault(f"{section_id}||{key}", []).append(cid)

                    section_chunk_idx += 1

                continue

            # Try adding the current paragraph to the existing buffer
            proposed = "\n\n".join(buffer_parts + [paragraph])
            proposed_tokens = token_count(tokenizer, proposed)

            # If adding this paragraph would exceed the target or maximum, finish the existing chunk first
            if buffer_parts and (proposed_tokens > TARGET_TOKENS or proposed_tokens > MAX_TOKENS):
                flush_buffer()

            buffer_parts.append(paragraph)
            buffer_refs.append((paragraph_index, paragraph))
            buffer_tokens = token_count(tokenizer, "\n\n".join(buffer_parts))

        # Flush any remaining paragraphs at the end of the section
        flush_buffer()

    return chunks, paragraph_to_chunks
