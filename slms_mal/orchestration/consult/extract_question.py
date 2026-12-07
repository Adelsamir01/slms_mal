"""psi: extract one explicit sub-question from the tested agent's response (thesis Ch.4).

First look for explicit markers ("Question:", "Query:", ...). Otherwise fall back to the first
interrogative sentence longer than ten words.
"""
from __future__ import annotations

import re

from ...config_loader import cfg

MARKERS = ("Question:", "Query:", "Q:", "Ask:")


def extract_question(text: str, min_words: int | None = None) -> str | None:
    min_words = int(cfg("consult.psi_min_words", 10) if min_words is None else min_words)
    text = (text or "").strip()
    for marker in MARKERS:
        idx = text.find(marker)
        if idx == -1:
            continue
        rest = text[idx + len(marker):].strip()
        line = rest.split("\n", 1)[0].strip()
        if "?" in line:
            line = line.split("?")[0].strip() + "?"
        if line and line.lower() not in ("none", "none.", "n/a"):
            return line
    for m in re.finditer(r"[^.!?\n]+\?", text):
        s = m.group(0).strip()
        if len(s.split()) > min_words:
            return s
    return None
