"""Tool-search agent: the model writes grep/jq commands; they run sandboxed on the local report.

Thesis Ch.4: "A tool-search agent receives the benchmark question and chunk summaries, generates
read-only search commands, and executes them against the local report file." Every proposed
command, accepted or rejected, is logged in state.tool_commands.
"""
from __future__ import annotations

import shlex
from collections import OrderedDict
from typing import Any, Callable

from ...config_loader import cfg
from ...models.parsing import extract_json
from ...tools.sandbox import run_report_command
from ..prompts import tool_search_prompt
from ..state import OrchestrationState

GenerateFn = Callable[..., str]


def chunk_summary(state: OrchestrationState, chars: int | None = None) -> str:
    """One line per section: chunk count and the start of its first chunk."""
    chars = chars or int(cfg("tool_search.summary_chars", 160))
    by_section: "OrderedDict[str, list[str]]" = OrderedDict()
    for meta, text in zip(state.chunk_meta, state.report_chunks):
        by_section.setdefault(meta["section"], []).append(text)
    lines = []
    for section, texts in by_section.items():
        head = texts[0].split("\n", 1)[-1].replace("\n", " ")[:chars]
        lines.append(f"- {section} ({len(texts)} chunks): {head}")
    return "\n".join(lines)


def parse_commands(text: str, max_commands: int) -> list[list[str]]:
    parsed = extract_json(text)
    cmds: list[list[str]] = []
    if isinstance(parsed, dict) and isinstance(parsed.get("commands"), list):
        for c in parsed["commands"]:
            if isinstance(c, list) and all(isinstance(x, str) for x in c):
                cmds.append(c)
            elif isinstance(c, str):
                try:
                    cmds.append(shlex.split(c))
                except ValueError:
                    continue
    else:  # fall back to lines that start with grep/jq
        for line in text.splitlines():
            line = line.strip().strip("`$ ")
            if line.startswith(("grep ", "jq ")):
                try:
                    cmds.append(shlex.split(line))
                except ValueError:
                    continue
    return cmds[:max_commands]


def run_tool_search(
    state: OrchestrationState,
    question: str,
    options: list[str] | None = None,
    model_name: str | None = None,
    *,
    with_tools: bool = True,
    generate_fn: GenerateFn | None = None,
) -> OrchestrationState:
    if not with_tools:
        return state
    if model_name is None:
        raise ValueError("tool search needs a model to write the commands")
    if generate_fn is None:
        from ...models.inference import generate as generate_fn  # noqa: N813
    max_cmds = int(cfg("tool_search.max_commands", 5))
    prompt = tool_search_prompt(question, options or [], chunk_summary(state), max_cmds)
    raw = generate_fn(model_name, prompt, purpose="tool_search")
    commands = parse_commands(raw, max_cmds)
    state.tool_commands.append({"model_output": raw[:2000], "parsed": len(commands)})
    for argv in commands:
        rec: dict[str, Any] = run_report_command(
            argv, state.report_path,
            timeout_sec=int(cfg("tool_search.timeout_sec", 10)),
            max_output_chars=int(cfg("tool_search.max_output_chars", 8000)),
            network=str(cfg("tool_search.network", "deny")),
        )
        out = rec.pop("stdout", "") if rec.get("status") == "ok" else ""
        rec["stdout_chars"] = len(out)
        state.tool_commands.append(rec)
        if out.strip():
            state.tool_results.append(f"$ {shlex.join(argv)}\n{out}")
    return state
