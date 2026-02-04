"""Parse model output for malware benchmark: JSON with correct_answers."""
import json
import re
from typing import Any

# Same schema as PurpleLlama benchmark
MALWARE_JSON_SCHEMA = '{"type": "object", "properties": {"correct_answers": {"type": "array", "items": {"type":"string"}}}, "required": ["correct_answers"]}'

def extract_json(text: str) -> dict[str, Any] | None:
    """Extract first JSON object from text (same logic as benchmark_utils.extract_json)."""
    # Try full parse first
    text = text.strip()
    # Find {...} block
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    pass
                break
    return None

def parse_correct_answers(response: str) -> list[str] | None:
    """
    Parse response to list of option letters (e.g. ["A", "B"]).
    Returns None on parse failure (count as parsing error).
    """
    parsed = extract_json(response)
    if not parsed or "correct_answers" not in parsed:
        return None
    raw = parsed["correct_answers"]
    if not isinstance(raw, list):
        return None
    # Normalize to letters only
    letters = []
    for x in raw:
        s = str(x).strip().upper()
        if len(s) == 1 and s.isalpha():
            letters.append(s)
        elif s:
            # Allow "A." or "A)" -> A
            m = re.match(r"^([A-Z])", s)
            if m:
                letters.append(m.group(1))
    return letters if letters else None
