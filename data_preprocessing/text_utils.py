"""
Normalize text and match evidence text
"""

import hashlib
import re
from typing import Any

WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: Any) -> str:
    """Normalize whitespace and common unicode spacing without changing wording"""

    if value is None:
        return ""
    
    text = str(value).replace("\u00a0", " ").replace("\u2009", " ")
    text = text.replace("\u2010", "-").replace("\u2011", "-")
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def normalize_for_match(value: Any) -> str:
    """A key for evidence-to-paragraph matching"""

    text = normalize_text(value).casefold()
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[‘’]", "'", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def stable_id(*parts: Any, length: int = 12) -> str:
    payload = "||".join(normalize_text(p) for p in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]