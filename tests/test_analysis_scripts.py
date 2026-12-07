"""Tests for the table/figure/statistics scripts on a synthetic run directory (no models, no GPU)."""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def load_script(rel: str):
    path = ROOT / "scripts" / rel
    spec = importlib.util.spec_from_file_location(path.stem + "_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_run(runs: Path, name: str, n: int = 30, seed: int = 0, with_traces: bool = True,
             backend: str = "hf", model: str = "Qwen3-4B") -> Path:
    rng = random.Random(seed)
    d = runs / name
    d.mkdir(parents=True)
    tiers = ["easy"] * 18 + ["medium"] * 8 + ["hard"] * 4
    preds, traces = [], []
    for i in range(n):
        gold = ["A", "B"] if i % 3 else ["C"]
        right = rng.random() < 0.4
        pred = gold if right else ["D"]
        preds.append({"prompt_id": i, "model": name, "difficulty": tiers[i % len(tiers)], "correct_options": gold,
                      "predicted_options": pred, "latency_s": 2.0,
                      "usage": [{"model": model, "backend": backend, "input_tokens": 1000, "output_tokens": 100}]})
        by_round = {str(r): (gold if (right or r >= 3) else ["D"]) for r in (1, 2, 3)}
        traces.append({"prompt_id": i, "trace": {
            "answer_by_round": by_round,
            "turns": [{"round": r, "agent": a, "answer": by_round[str(r)] if a == "A" else ["E"]}
                      for r in (1, 2, 3) for a in ("A", "B")]}})
    (d / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
    if with_traces:
        (d / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    return d


def test_bootstrap_se_positive_and_deterministic(tmp_path):
    bs = load_script("bootstrap.py")
    d = make_run(tmp_path, "solo__Qwen3-4B")
    recs = bs.load_predictions(d)
    a = bs.bootstrap(recs, 200, 7)
    b = bs.bootstrap(recs, 200, 7)
    assert a["se"] > 0
    assert a == b
    assert a["ci95"][0] <= a["overall"] <= a["ci95"][1] + 1e-9
    d2 = make_run(tmp_path, "solo__Other", seed=1)
    pr = bs.paired(recs, bs.load_predictions(d2), 100, 7)
    assert pr["n_common_questions"] == 30
    assert bs.main([str(d), "--resamples", "50", "--seed", "1", "--out", str(tmp_path / "b.json")]) == 0


def test_debate_rounds(tmp_path):
    dr = load_script("debate_rounds.py")
    d = make_run(tmp_path, "debate__Qwen3-4B__Foundation-Sec-8B__r3")
    rows = dr.rounds_table(d, [1, 2, 3, 7])
    adj = {r["round"]: r for r in rows if r["series"] == "adjudicated"}
    assert set(adj) == {1, 2, 3}  # round 7 was never reached
    assert adj[3]["overall"] == pytest.approx(100.0)
    assert adj[1]["overall"] < adj[3]["overall"]
    agent_a = {r["round"]: r for r in rows if r["series"] == "agent_a"}
    assert agent_a[1]["overall"] == pytest.approx(adj[1]["overall"])


def test_make_tables_reproduced_vs_not_run(tmp_path):
    mt = load_script("make_tables.py")
    runs = tmp_path / "runs"
    d = make_run(runs, "solo__Qwen3-4B")
    ref = mt.load_reference()
    out = tmp_path / "tables"
    mt.build_all(runs, out, ref)
    text = (out / "table_4_1_single_model.md").read_text()
    row_q = next(line for line in text.splitlines() if line.startswith("| Qwen3-4B |"))
    acc = mt.run_accuracy(d)
    assert f"{acc['overall']:.2f}" in row_q and "not run" not in row_q
    assert "16.58" in row_q  # published value shown next to it
    row_other = next(line for line in text.splitlines() if line.startswith("| Qwen3-0.6B |"))
    assert "not run" in row_other
    c2 = (out / "table_C2_debate_matrix.csv").read_text()
    assert "not run" in c2


def test_make_tables_finds_r7_suffix(tmp_path):
    mt = load_script("make_tables.py")
    make_run(tmp_path, "debate__Foundation-Sec-8B__Qwen3-4B__r7")
    assert mt.debate_pair_run(tmp_path, "Qwen3-4B", "Foundation-Sec-8B") is not None


def test_cost_latency_null_price_not_invented(tmp_path):
    cl = load_script("cost_latency.py")
    local = make_run(tmp_path, "solo__Qwen3-4B")
    api = make_run(tmp_path, "solo__GPT-5.2", backend="openai_compat", model="GPT-5.2")
    r_local = cl.run_cost(local, lambda m: {"input": 0.0, "output": 0.0})
    assert r_local["cost_usd"] == 0.0 and r_local["latency_s_mean"] == pytest.approx(2.0)
    r_api = cl.run_cost(api, lambda m: {"input": None, "output": None})
    assert r_api["cost_usd"] is None and r_api["cost_status"] == "price not set"
    r_priced = cl.run_cost(api, lambda m: {"input": 1.0, "output": 10.0})
    assert r_priced["cost_usd"] == pytest.approx(30 * (1000 / 1e6 * 1 + 100 / 1e6 * 10))
    assert r_priced["cost_usd_per_609"] == pytest.approx(r_priced["cost_usd"] * 609 / 30)
    cl.default_price_lookup = lambda m: {"input": 1.0, "output": 10.0}
    with pytest.raises(SystemExit):  # a price is used without --price-date
        cl.main([str(api), "--out", str(tmp_path / "t46")])
    assert cl.main([str(api), "--price-date", "2026-12-07", "--out", str(tmp_path / "t46")]) == 0


def test_ngram_overlap_tiny_corpus(tmp_path):
    ng = load_script("contamination/ngram_overlap.py")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    sentence = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    (corpus / "a.txt").write_text("prefix " + sentence)
    (corpus / "b.json").write_text(json.dumps({"x": ["unrelated text only"]}))
    res = ng.overlap([sentence, "completely different words that never appear anywhere in the corpus at all ok"],
                     ng.corpus_texts(corpus), n=13)
    assert res["matched_ngrams"] == 2  # both 13-grams of the 14-word sentence
    assert res["texts_with_a_match"] == 1
    assert 0 < res["overlap"] < 1


def test_ts_guessing_helpers():
    ts = load_script("contamination/ts_guessing.py")
    q = {"prompt_id": 0, "question": "q", "difficulty": "easy", "options": ["A. Alpha", "B. Beta", "C. Gamma"],
         "correct_options": ["B", "C"]}
    letter, shown, gold = ts.mask_question(q)
    assert letter == "B" and gold == "Beta" and "B. Beta" not in shown
    assert ts.normalise("  Beta. ") == "beta"
    qs = [dict(q, prompt_id=i, difficulty=d) for i, d in enumerate(["easy"] * 30 + ["medium"] * 15 + ["hard"] * 5)]
    ids = ts.stratified_sample(qs, 10, 1)
    assert len(ids) == 10 and ids == ts.stratified_sample(qs, 10, 1)
    base = ts.random_baselines(qs)
    assert base["exact_set_pct"] == pytest.approx(100 / 7)
