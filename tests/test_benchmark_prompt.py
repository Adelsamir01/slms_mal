"""slms_mal.benchmark must reproduce PurpleLlama's report reduction and prompt exactly."""
from __future__ import annotations

import ast
import copy
import re
import textwrap
from typing import Any, Dict, List, Union

from conftest import requires_data

from slms_mal import benchmark as b
from slms_mal.paths import get_benchmark_root

UPSTREAM = get_benchmark_root() / "CybersecurityBenchmarks" / "benchmark" / "crwd_meta" / "malware_analysis.py"


def _upstream_functions():
    """Pull remove_hash_values, _truncate_report and the prompt f-string out of the upstream file
    without importing it (it needs PurpleLlama's runtime dependencies)."""
    src = UPSTREAM.read_text()
    tree = ast.parse(src)
    ns: dict[str, Any] = {"re": re, "copy": copy, "Dict": Dict, "List": List, "Union": Union, "Any": Any,
                          "SIGNATURE_DESCRIPTION_LEN": 50}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "remove_hash_values":
            exec(compile(ast.Module([node], []), "up", "exec"), ns)
        if isinstance(node, ast.ClassDef):
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name in ("_truncate_report", "_create_prompt"):
                    ns["src_" + f.name] = ast.get_source_segment(src, f)
    trunc_src = textwrap.dedent(ns["src__truncate_report"]).replace("(self, ", "(")
    exec(trunc_src, ns)
    return ns


@requires_data
def test_truncate_report_matches_upstream():
    up = _upstream_functions()
    q = b.load_questions(limit=3)
    for item in q:
        report = b.load_report(item["sha256"], item["attack"])
        assert b.truncate_report(report) == up["_truncate_report"](copy.deepcopy(report))


@requires_data
def test_solo_prompt_matches_upstream_template():
    up = _upstream_functions()["src__create_prompt"]
    m = re.search(r'prompt = f"""(.*?)"""', up, re.S)
    template = m.group(1)
    q = b.load_questions(limit=1)[0]
    rep = "REPORT"
    expected = template.replace("{truncated_report}", rep).replace("{question}", q["question"]) \
        .replace("{options}", str(q["options"])).replace("{{", "{").replace("}}", "}")
    assert b.solo_prompt(rep, q["question"], q["options"]) == expected


def test_fit_report_cuts_only_the_report_tail():
    build = lambda r: f"REPORT<{r}> QUESTION?"  # noqa: E731
    count = lambda p: len(p.split())  # noqa: E731
    report = " ".join(f"w{i}" for i in range(100))
    prompt, info = b.fit_report(report, build, count, budget=20)
    assert prompt.endswith("QUESTION?") and count(prompt) <= 20 and info["cut"]
    assert report.startswith(prompt[len("REPORT<"):prompt.index(">")])
    prompt2, info2 = b.fit_report("short", build, count, budget=20)
    assert not info2["cut"] and prompt2 == build("short")
