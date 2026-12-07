from __future__ import annotations

import pytest

from slms_mal.orchestration.agentic.enrichment import find_triggers, run_enrichment
from slms_mal.orchestration.state import OrchestrationState
from slms_mal.tools import mitre

TECH = {
    "T1059": {"name": "Command and Scripting Interpreter", "description": "Adversaries may abuse interpreters.", "deprecated": False},
    "T1547.001": {"name": "Registry Run Keys / Startup Folder", "description": "Run keys persistence.", "deprecated": False},
    "T1003": {"name": "OS Credential Dumping", "description": "Dump credentials.", "deprecated": False},
}


def test_triggers_ids_then_terms():
    vocab = mitre.derive_vocabulary(TECH)
    assert vocab["os credential dumping"] == ["T1003"]
    trig = find_triggers(["uses T1059 and T1547.001", "performs OS credential dumping"], vocab)
    assert [t["technique_id"] for t in trig] == ["T1059", "T1547.001", "T1003"]
    assert [t["trigger"] for t in trig] == ["id", "id", "term"]


def test_enrichment_appends_real_text():
    st = OrchestrationState(report_chunks=["sig attck_id T1059"])
    st = run_enrichment(st, techniques=TECH)
    assert st.enrichments == ["T1059 Command and Scripting Interpreter: Adversaries may abuse interpreters."]


@pytest.mark.skipif(not mitre.stix_path().exists(), reason="run scripts/fetch_mitre_attack.py")
def test_pinned_stix_bundle_gives_real_descriptions():
    t = mitre.load_techniques()
    assert t["T1059"]["name"] == "Command and Scripting Interpreter"
    assert "interpreter" in t["T1059"]["description"].lower()
    assert mitre.get_mitre_description("T1059").startswith("T1059 Command and Scripting Interpreter: ")
