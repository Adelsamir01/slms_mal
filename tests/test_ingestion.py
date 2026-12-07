from __future__ import annotations

import json

from conftest import requires_data

from slms_mal.benchmark import load_questions, load_report
from slms_mal.orchestration.agentic.ingestion import chunk_report, chunk_text, extract_sections
from slms_mal.tools.tokenization import regex_spans


def test_chunk_text_size_and_overlap():
    text = " ".join(f"t{i}" for i in range(1200))
    chunks = chunk_text(text, regex_spans(text), max_tokens=512, overlap=64)
    assert [len(regex_spans(c)) for c in chunks] == [512, 512, 304]
    first, second = regex_spans(chunks[0]), chunks[1]
    tail = chunks[0][first[-64][0]:]
    assert second.startswith(tail)


@requires_data
def test_every_record_lands_in_some_chunk():
    seen = set()
    for q in load_questions():
        key = (q["sha256"], q["attack"])
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > 8:
            break
        report = load_report(*key)
        sections = extract_sections(report)
        n_records = sum(len(v) for v in sections.values())
        expected = len(report.get("signatures", [])) + len(report.get("processes", []) or []) + \
            len(report.get("mitre_attcks", []) or [])
        assert n_records >= expected
        chunks = chunk_report(report, span_fn=regex_spans)
        for section, records in sections.items():
            # the chunks of a section, headers removed, must tile the whole section text
            full = f"[{section}]\n" + "\n".join(records)
            pieces = [c["text"] if c["index"] == 0 else c["text"].split("\n", 1)[1]
                      for c in chunks if c["section"] == section]
            assert pieces, section
            pos_end = 0
            for piece in pieces:
                start = full.find(piece, max(0, pos_end - len(piece)))
                assert start != -1 and start <= pos_end + 1, section
                pos_end = max(pos_end, start + len(piece))
            assert full[pos_end:].strip() == "", section
        for sig in report.get("signatures", []):
            assert any(json.dumps(sig, ensure_ascii=False) in r for v in sections.values() for r in v)
