"""Extract one explicit question from tested agent output (psi)."""
from __future__ import annotations

import re

def extract_question(text: str) -> str | None:
    """
    Extract explicit question: look for markers (e.g. "Question:", "?") or first long interrogative.
    Returns None if no question found.
    """
    text = text.strip()
    # Explicit markers
    for marker in ("Question:", "Q:", "Ask:", "Query:"):
        if marker in text:
            idx = text.find(marker)
            rest = text[idx + len(marker) :].strip()
            # Take until next newline or end
            end = rest.find("\n")
            q = (rest[:end] if end != -1 else rest).strip()
            if q.endswith("?") and len(q) > 10:
                return q
            if "?" in q:
                return q.split("?")[0].strip() + "?"
    # First sentence ending with ?
    for m in re.finditer(r"[^.!?\n]+\?", text):
        s = m.group(0).strip()
        if len(s) > 15:
            return s
    return None
