"""Token spans for chunking: (start_char, end_char) per token, so chunks are exact slices of the text.

Slicing by character offsets (not decode(ids)) keeps the original text intact even with an uncased
tokenizer such as MiniLM's.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable

SpanFn = Callable[[str], "list[tuple[int, int]]"]

_REGEX = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def regex_spans(text: str) -> list[tuple[int, int]]:
    """Word/punctuation tokens. Used only by tests or when tokenizer: regex is configured."""
    return [m.span() for m in _REGEX.finditer(text)]


@lru_cache(maxsize=None)
def get_span_fn(tokenizer_name: str, revision: str | None = None) -> SpanFn:
    if tokenizer_name == "regex":
        return regex_spans
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name, revision=revision, use_fast=True)
    if not tok.is_fast:
        raise ValueError(f"{tokenizer_name}: a fast tokenizer (offset mapping) is required for chunking")

    def spans(text: str) -> list[tuple[int, int]]:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        return [tuple(o) for o in enc["offset_mapping"] if o[1] > o[0]]

    return spans
