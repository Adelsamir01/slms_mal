from __future__ import annotations

import json

import pytest

from slms_mal.tools.sandbox import CommandRejected, network_wrapper, run_report_command, run_sandboxed, validate_command

pytestmark = pytest.mark.skipif(network_wrapper() is None, reason="no sandbox-exec / unshare -rn on this host")


@pytest.fixture
def report(tmp_path):
    p = tmp_path / "abc123"
    p.write_text(json.dumps({"signatures": [{"name": "Writes registry run key", "category": "Persistence"}]}))
    (tmp_path / "secret.txt").write_text("TOPSECRET")
    return p


def test_jq_and_grep_run(report):
    r = run_report_command(["jq", "-r", ".signatures[].name"], report)
    assert r["status"] == "ok" and "Writes registry run key" in r["stdout"]
    r = run_report_command(["grep", "-o", "-i", "registry run"], report)
    assert r["status"] == "ok" and r["stdout"].strip().lower() == "registry run"


@pytest.mark.parametrize("argv", [
    ["cat", "secret.txt"],
    ["sh", "-c", "ls"],
    ["grep", "-r", "TOP", "."],
    ["grep", "-f", "secret.txt"],
    ["grep", "--include=*", "x"],
    ["grep", "TOP", "secret.txt"],
    ["jq", "--rawfile", "a", "secret.txt", "."],
    ["jq", "-L", ".", "."],
    ["jq", 'include "secret"; .'],
    ["jq", "$ENV"],
    ["grep", "-m", "999", "x"],
])
def test_rejected(argv, report):
    with pytest.raises(CommandRejected):
        validate_command(argv)
    assert run_report_command(argv, report)["status"] == "rejected"


def test_no_network_and_empty_env():
    out, _, rc = run_sandboxed(["/usr/bin/env"])
    assert rc == 0 and out.strip() == "LC_ALL=C"
    _, _, rc = run_sandboxed(["/usr/bin/curl", "-s", "-m", "5", "https://example.com"])
    assert rc != 0


def test_output_cap(report, tmp_path):
    big = tmp_path / "big"
    big.write_text(json.dumps({"x": "y" * 50000}))
    r = run_report_command(["jq", "-r", ".x"], big, max_output_chars=100)
    assert len(r["stdout"]) == 100
