#!/usr/bin/env python3
"""Contamination audit, part 2 (Appendix C): n-gram overlap of benchmark questions with a corpus.

    Overlap_n(T, C) = |{g in ngrams_n(T) : g in C}| / |ngrams_n(T)|,   n = 13

T is the set of benchmark question stems (optionally plus option texts); C is a reference corpus
you supply with --corpus (a directory of .txt / .json / .jsonl files, read recursively).

Tokenisation: lower-case, words = runs of [a-z0-9]. The corpus n-grams are held in memory.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from slms_mal.benchmark import load_questions  # noqa: E402

_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def ngrams(toks: list[str], n: int) -> Iterable[tuple[str, ...]]:
    return (tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def corpus_texts(corpus: Path) -> Iterable[str]:
    for p in sorted(Path(corpus).rglob("*")):
        if not p.is_file():
            continue
        if p.suffix == ".txt":
            yield p.read_text(errors="replace")
        elif p.suffix == ".json":
            yield from _strings(json.loads(p.read_text(errors="replace")))
        elif p.suffix == ".jsonl":
            for line in p.read_text(errors="replace").splitlines():
                if line.strip():
                    yield from _strings(json.loads(line))


def benchmark_texts(questions: list[dict[str, Any]], include_options: bool) -> list[str]:
    out = []
    for q in questions:
        out.append(q["question"])
        if include_options:
            out.extend(re.sub(r"^\s*[A-Za-z][.)]\s*", "", o) for o in q["options"])
    return out


def overlap(test_texts: list[str], corpus: Iterable[str], n: int = 13) -> dict[str, Any]:
    corpus_grams: set[tuple[str, ...]] = set()
    for text in corpus:
        corpus_grams.update(ngrams(tokens(text), n))
    test_grams = [g for t in test_texts for g in ngrams(tokens(t), n)]
    matched = [g for g in test_grams if g in corpus_grams]
    texts_with_match = sum(any(g in corpus_grams for g in ngrams(tokens(t), n)) for t in test_texts)
    return {"n": n, "test_ngrams": len(test_grams), "matched_ngrams": len(matched),
            "overlap": (len(matched) / len(test_grams)) if test_grams else 0.0,
            "texts": len(test_texts), "texts_with_a_match": texts_with_match,
            "matched_examples": sorted({" ".join(g) for g in matched})[:200]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", type=Path, required=True, help="directory of .txt/.json/.jsonl reference texts")
    p.add_argument("--n", type=int, default=13)
    p.add_argument("--include-options", action="store_true", help="also test the option texts")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "contamination" / "ngram_overlap.json")
    args = p.parse_args(argv)
    if not args.corpus.is_dir():
        p.error(f"{args.corpus} is not a directory")
    res = overlap(benchmark_texts(load_questions(), args.include_options), corpus_texts(args.corpus), args.n)
    res["corpus"] = str(args.corpus)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Overlap_{res['n']} = {100 * res['overlap']:.3f}% ({res['matched_ngrams']}/{res['test_ngrams']} n-grams; "
          f"{res['texts_with_a_match']}/{res['texts']} texts with a match). Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
