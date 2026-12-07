"""Parse model output for the malware benchmark: a JSON object with `correct_answers`.

Two modes:
  upstream  PurpleLlama's own rule (benchmark_utils.extract_json + malware_analysis scoring): parse
            the whole text, else the *first* balanced {...} (string-aware); the `correct_answers`
            list is used as returned, without normalisation. Used for single-pass baselines so they
            are scored exactly like the benchmark.
  last      for this repo's reason-then-answer prompts: the *last* balanced {...} that parses and
            contains `correct_answers` (earlier braces may be quoted report records), with letters
            normalised ("a", "A.", "A) text" -> "A").
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterator

# Same schema as PurpleLlama benchmark
MALWARE_JSON_SCHEMA = '{"type": "object", "properties": {"correct_answers": {"type": "array", "items": {"type":"string"}}}, "required": ["correct_answers"]}'


def _balanced_objects(text: str, start: int = 0) -> Iterator[tuple[int, int]]:
    """Yield (start, end) of top-level balanced {...} spans, ignoring braces inside strings."""
    i = text.find("{", start)
    while i != -1:
        depth, in_string, escape = 0, False, False
        end = -1
        for j in range(i, len(text)):
            ch = text[j]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = j + 1
                        break
        if end == -1:
            return
        yield i, end
        i = text.find("{", end)


def extract_json(text: str) -> dict[str, Any] | None:
    """PurpleLlama benchmark_utils.extract_json: whole text, else the first balanced object."""
    if not text or not text.strip():
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    for s, e in _balanced_objects(text):
        try:
            parsed = json.loads(text[s:e])
        except json.JSONDecodeError:
            return None  # upstream gives up after the first balanced object
        return parsed if isinstance(parsed, dict) else None
    return None


def extract_last_answer_json(text: str) -> dict[str, Any] | None:
    found = None
    for s, e in _balanced_objects(text or ""):
        try:
            parsed = json.loads(text[s:e])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "correct_answers" in parsed:
            found = parsed
    return found


def _normalise(raw: list[Any]) -> list[str]:
    letters: list[str] = []
    for x in raw:
        s = str(x).strip().upper()
        m = re.match(r"^([A-Z])(?:$|[.):\s])", s)
        if m:
            letters.append(m.group(1))
    return letters


def parse_correct_answers(response: str, mode: str = "last") -> list[str] | None:
    """Option letters, or None on a parsing error. An explicit empty list is returned as []."""
    if mode == "upstream":
        parsed = extract_json(response)
        if not parsed or not isinstance(parsed.get("correct_answers"), list):
            return None
        return [str(x) for x in parsed["correct_answers"]]
    if mode != "last":
        raise ValueError(f"unknown parse mode {mode!r}")
    parsed = extract_last_answer_json(response)
    if not parsed or not isinstance(parsed.get("correct_answers"), list):
        return None
    return _normalise(parsed["correct_answers"])
