#!/usr/bin/env python3
"""Consistency check of the published accuracies in reference/published_results.yaml.

A single run's tier accuracy must be k/n with n = 451 (Easy), 136 (Medium) or 22 (Hard), and the
overall value must equal (451*Easy + 136*Medium + 22*Hard)/609. This lists every published value
that is not of that form, with the implied count, at two tolerances: `2dp` (the values are exact to
the 2 decimals printed in the thesis) and the lenient `1dp` (as if they had been rounded to 1 decimal).
Values that are averages over several runs would legitimately fail the k/n test; say so next
to them if that is the case. The YAML was checked row by row against the thesis LaTeX source.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
N = {"easy": 451, "medium": 136, "hard": 22}


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


# (tier tolerance, overall tolerance) in percentage points. "2dp": the values are exact to the 2
# decimals printed. "1dp": lenient, as if every value had only been given to 1 decimal.
TOLERANCES = {"2dp": (0.006, 0.011), "1dp": (0.051, 0.1)}


def check(ref: dict, precision: str = "2dp") -> tuple[int, list[tuple[str, str, float, str]]]:
    tier_tol, overall_tol = TOLERANCES[precision]
    problems: list[tuple[str, str, float, str]] = []
    total = 0

    def visit(node, path: str) -> None:
        nonlocal total
        if not isinstance(node, dict):
            return
        if any(_num(node.get(t)) for t in N):
            for tier, n in N.items():
                v = node.get(tier)
                if _num(v):
                    total += 1
                    if abs(round(v / 100 * n) / n * 100 - v) > tier_tol:
                        problems.append((path, tier, v, f"{v / 100 * n:.2f} of {n} questions"))
            if all(_num(node.get(t)) for t in N) and _num(node.get("overall")):
                w = sum(N[t] * node[t] for t in N) / 609
                if abs(w - node["overall"]) > overall_tol:
                    problems.append((path, "overall", node["overall"], f"weighted formula gives {w:.2f}"))
        for k, v in node.items():
            visit(v, f"{path}/{k}")

    visit(ref, "")
    return total, problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", type=Path, default=ROOT / "reference" / "published_results.yaml")
    p.add_argument("--precision", choices=sorted(TOLERANCES), default="2dp",
                   help="2dp: values exact to 2 decimals (default); 1dp: lenient, 1-decimal rounding")
    args = p.parse_args(argv)
    with open(args.reference) as f:
        ref = yaml.safe_load(f)
    for prec in sorted(TOLERANCES):
        t, probs = check(ref, prec)
        n_o = sum(1 for p_ in probs if p_[1] == "overall")
        print(f"[{prec}] {len(probs) - n_o} of {t} tier values not k/n; {n_o} overall values off the formula")
    total, problems = check(ref, args.precision)
    n_overall = sum(1 for p_ in problems if p_[1] == "overall")
    print(f"{len(problems) - n_overall} of {total} published tier values are not k/n; "
          f"{n_overall} overall values do not match the weighted formula")
    for path, field, value, note in problems:
        print(f"  {path:45s} {field:8s} {value:6.2f}%  -> {note}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
