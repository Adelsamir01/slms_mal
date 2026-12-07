from __future__ import annotations

from conftest import slow

from slms_mal.orchestration.agentic.evidence_miner import run_evidence_miner
from slms_mal.orchestration.grounding import check_grounding, evidence_supported_answer, split_claims, verify
from slms_mal.orchestration.state import OrchestrationState


def _state():
    return OrchestrationState(
        report_chunks=["persistence via registry run key autostart", "the process loads a font file"],
        chunk_meta=[{"section": "registry_changes", "index": 0}, {"section": "extracted_strings", "index": 0}],
        enrichments=["T1547 registry run keys persistence autostart"],
        tool_results=["$ grep x\nregistry run key persistence"],
    )


def test_threshold_is_strict_and_from_config(fake_embedder):
    st = run_evidence_miner(_state(), "which persistence registry run key autostart is used")
    assert st.evidence_candidates == 4
    assert all(it["confidence"] > 0.65 for it in st.evidence_items)
    assert all("font" not in it["snippet"] for it in st.evidence_items)
    st2 = run_evidence_miner(_state(), "unrelated words entirely", confidence_threshold=0.65)
    assert st2.evidence_items == [] and not st2.evidence_fallback_used


def test_claim_splitting_skips_json_and_short():
    claims = split_claims('The sample writes a registry run key for persistence.\nOK.\n{"correct_answers": ["A"]}')
    assert claims == ["The sample writes a registry run key for persistence."]


def test_grounding_and_fallback(fake_embedder):
    ev = ["registry run key persistence autostart value written"]
    good = check_grounding("The malware writes a registry run key persistence autostart value.", ev, lam=0.55)
    bad = check_grounding("The malware encrypts every document with ransomware keys today.", ev, lam=0.55)
    assert good["valid"] and not bad["valid"]
    opts = ["A. Registry run key persistence", "B. Ransomware encryption", "C. Font loading"]
    ans, scores = evidence_supported_answer(opts, ev, lam=0.55)
    assert ans == ["A"] and scores["A"] > scores["B"]
    out, rep = verify(["B"], "The malware encrypts every document with ransomware keys today.", opts, ev,
                      action="fallback")
    assert out == ["A"] and rep["fallback_used"]
    out, rep = verify(["B"], "The malware encrypts every document with ransomware keys today.", opts, ev,
                      action="flag")
    assert out == ["B"] and not rep["fallback_used"] and not rep["valid"]


@slow
def test_minilm_relevant_beats_irrelevant():
    from slms_mal.tools.embeddings import MiniLMEmbedder, cosine_matrix

    emb = MiniLMEmbedder()
    q = emb.encode(["Which registry keys does the malware use for persistence?"])
    s = emb.encode(["Writes HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run to start at logon",
                    "The image has a resolution of 1920x1080 pixels"])
    sims = cosine_matrix(s, q)[:, 0]
    assert sims[0] > sims[1] + 0.1
