"""Debate adjudication.

Rule `vote`, symmetric in the two agents (the published partner matrix is symmetric):
  1. If both agents' answers in the last round are valid and identical, return that answer.
  2. Otherwise count every valid answer set given by either agent in any round <= T; return the
     most frequent set. Ties: the set given most recently; then the lexicographically smallest set.
  3. If no answer is valid (unparsed, or ungrounded under the grounding constraint), apply 2 to
     every parsed answer; if nothing parsed, return [].
"""
from __future__ import annotations

from typing import Any


def _key(ans: list[str]) -> tuple[str, ...]:
    return tuple(sorted(set(ans)))


def adjudicate(turns: list[dict[str, Any]], upto_round: int | None = None) -> list[str]:
    """turns: [{round, agent, answer (list|None), valid (bool)}]."""
    if upto_round is not None:
        turns = [t for t in turns if t["round"] <= upto_round]
    if not turns:
        return []
    last_round = max(t["round"] for t in turns)
    last = [t for t in turns if t["round"] == last_round]
    if len(last) == 2 and all(t["answer"] and t["valid"] for t in last) and \
            _key(last[0]["answer"]) == _key(last[1]["answer"]):
        return list(_key(last[0]["answer"]))
    for pool in ([t for t in turns if t["answer"] and t["valid"]], [t for t in turns if t["answer"]]):
        if not pool:
            continue
        stats: dict[tuple[str, ...], list[int]] = {}
        for t in pool:
            k = _key(t["answer"])
            s = stats.setdefault(k, [0, 0])
            s[0] += 1
            s[1] = max(s[1], t["round"])
        best = sorted(stats.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))[0][0]
        return list(best)
    return []
