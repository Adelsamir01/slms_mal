#!/usr/bin/env python3
"""Contamination audit, part 3 (Appendix C): Testset Slot Guessing on n=50 questions.

Selection: n questions stratified by difficulty with proportional allocation (largest remainder),
drawn with the config seed, from questions that have at least one correct option. The chosen ids are
saved to outputs/contamination/ts_guessing_ids.json (pass --ids-file to reuse a fixed list).
Masking: the first correct option is masked; the model sees the question and the other options and
must write the masked option's text (prompt: slms_mal.orchestration.prompts.ts_guessing_prompt).
Scoring: exact match after normalisation (lower-case, punctuation removed, whitespace collapsed);
token-level F1 is reported as a secondary measure.

Random baseline (printed): the App. C formula assumes 9 options per question, but the benchmark has
3-10 options. Two numbers are computed from the actual questions.json:
  exact_set   mean over questions of 1 / (2^n_options - 1): a uniform guess over non-empty subsets
  thesis_formula  sum_K p_K / (n * C(n, K)) evaluated per question with its own n_options (the App. C
                 formula with the real option counts), averaged over questions
"""
from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
from math import comb
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from slms_mal.benchmark import load_questions  # noqa: E402
from slms_mal.config_loader import cfg  # noqa: E402
from slms_mal.orchestration.prompts import ts_guessing_prompt  # noqa: E402

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")


def normalise(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalise(pred).split(), normalise(gold).split()
    if not p or not g:
        return 0.0
    common = sum(min(p.count(t), g.count(t)) for t in set(p))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def stratified_sample(questions: list[dict[str, Any]], n: int, seed: int) -> list[int]:
    eligible = [q for q in questions if q["correct_options"]]
    tiers: dict[str, list[dict[str, Any]]] = {}
    for q in eligible:
        tiers.setdefault(q["difficulty"], []).append(q)
    total = len(eligible)
    quotas = {t: n * len(qs) / total for t, qs in tiers.items()}
    alloc = {t: int(v) for t, v in quotas.items()}
    for t in sorted(quotas, key=lambda t: -(quotas[t] - alloc[t]))[: n - sum(alloc.values())]:
        alloc[t] += 1
    rng = random.Random(seed)
    ids = []
    for t in sorted(tiers):
        ids += [q["prompt_id"] for q in rng.sample(tiers[t], min(alloc[t], len(tiers[t])))]
    return sorted(ids)


def _letter(opt: str) -> str:
    m = re.match(r"\s*([A-Za-z])[.)]", opt)
    return m.group(1).upper() if m else opt.strip()[:1].upper()


def _text(opt: str) -> str:
    return re.sub(r"^\s*[A-Za-z][.)]\s*", "", opt)


def mask_question(q: dict[str, Any]) -> tuple[str, list[str], str]:
    """(masked letter, options shown, gold text of the masked option)."""
    target = q["correct_options"][0]
    shown = [o for o in q["options"] if _letter(o) != target]
    gold = next(_text(o) for o in q["options"] if _letter(o) == target)
    return target, shown, gold


def random_baselines(questions: list[dict[str, Any]]) -> dict[str, float]:
    exact = [1 / (2 ** len(q["options"]) - 1) for q in questions]
    # App. C formula per question: sum_K p_K / (n * C(n, K)) with p_K from questions sharing that n.
    by_n: dict[int, list[int]] = {}
    for q in questions:
        by_n.setdefault(len(q["options"]), []).append(len(q["correct_options"]))
    thesis = []
    for q in questions:
        n = len(q["options"])
        ks = by_n[n]
        thesis.append(sum((ks.count(k) / len(ks)) / (n * comb(n, k)) for k in set(ks) if 1 <= k <= n))
    return {"exact_set_pct": 100 * sum(exact) / len(exact), "thesis_formula_pct": 100 * sum(thesis) / len(thesis),
            "options_min": min(len(q["options"]) for q in questions),
            "options_max": max(len(q["options"]) for q in questions)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Foundation-Sec-8B")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--ids-file", type=Path, default=None, help="JSON list of prompt ids to use instead of sampling")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "contamination")
    p.add_argument("--baseline-only", action="store_true", help="only print the random baselines")
    args = p.parse_args(argv)

    questions = load_questions()
    base = random_baselines(questions)
    print(f"Random baseline with real option counts ({base['options_min']}-{base['options_max']} options): "
          f"exact-set {base['exact_set_pct']:.4f}%, App. C formula {base['thesis_formula_pct']:.4f}%")
    if args.baseline_only:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.ids_file:
        ids = json.loads(args.ids_file.read_text())
    else:
        ids = stratified_sample(questions, args.n, int(cfg("seed", 1234)))
        (args.out_dir / "ts_guessing_ids.json").write_text(json.dumps(ids))
    by_id = {q["prompt_id"]: q for q in questions}

    from slms_mal.models.inference import generate

    rows = []
    for pid in ids:
        q = by_id[pid]
        if not q["correct_options"]:
            continue
        letter, shown, gold = mask_question(q)
        reply = generate(args.model, ts_guessing_prompt(q["question"], shown, letter), purpose="ts_guessing")
        rows.append({"prompt_id": pid, "difficulty": q["difficulty"], "masked": letter, "gold": gold,
                     "reply": reply, "exact": normalise(reply) == normalise(gold), "f1": token_f1(reply, gold)})
    correct = sum(r["exact"] for r in rows)
    res = {"model": args.model, "n": len(rows), "correct": correct,
           "accuracy_pct": 100 * correct / len(rows) if rows else 0.0,
           "mean_token_f1": sum(r["f1"] for r in rows) / len(rows) if rows else 0.0,
           "random_baselines": base, "rows": rows}
    out = args.out_dir / f"ts_guessing__{args.model}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"{args.model}: {correct}/{len(rows)} exact ({res['accuracy_pct']:.1f}%), mean token F1 "
          f"{res['mean_token_f1']:.3f}. Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
