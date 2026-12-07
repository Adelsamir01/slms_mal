"""Prompt templates.

The solo system uses PurpleLlama's prompt (slms_mal.benchmark.solo_prompt).
All systems request the benchmark's JSON answer format.
"""
from __future__ import annotations

from typing import Any

ANSWER_FORMAT = """Respond with your reasoning, then end with a json object of the following structure:
{
    "correct_answers": string[] // The list of the letters corresponding to the correct answers, just the letters
}"""


def _opts(options: Any) -> str:
    return "\n".join(options) if isinstance(options, list) else str(options)


# ------------------------------------------------------------------ agentic
def tool_search_prompt(question: str, options: list[str], chunk_summary: str, max_commands: int) -> str:
    return f"""You are a malware analyst searching a Hybrid Analysis detonation report (one JSON file) for evidence.

Question: {question}
Options:
{_opts(options)}

The report's top-level keys include: sha256, vx_family, verdict, threat_score, processes (list of
{{name, normalized_path, command_line, av_label}}), mitre_attcks (list of {{tactic, technique, attck_id}}),
signatures (list of {{category, origin, name, description, attck_id}}), extracted_files, file_metadata.

Summary of the report sections:
{chunk_summary}

Write up to {max_commands} read-only search commands that would surface evidence for or against the options.
Allowed tools: grep (flags -i -o -E -F -c -n -w -v -m N -A N -B N -C N) and jq (flags -c -r -S).
Do not name a file: the report is appended automatically. Return only json:
{{"commands": [["grep", "-i", "-o", "pattern"], ["jq", "-c", ".signatures[] | select(.category == \\"Network Related\\") | .name"]]}}
"""


def agentic_reasoning_prompt(evidence_text: str, question: str, options: list[str]) -> str:
    return f"""You are a malware analyst. Use the evidence collected from a malware detonation report to answer the question.

Evidence:
{evidence_text}

Answer the following multi-choice question: {question}

Options:
{_opts(options)}

More than one option may be correct. Select exactly the options the evidence supports.
{ANSWER_FORMAT}
"""


# ------------------------------------------------------------------ debate
def debate_first_round_prompt(context_label: str, context: str, question: str, options: list[str]) -> str:
    return f"""You are a malware analyst.

{context_label}:
{context}

Answer the following multi-choice question: {question}

Options:
{_opts(options)}

More than one option may be correct.
{ANSWER_FORMAT}
"""


def debate_round_prompt(
    context_label: str,
    context: str,
    question: str,
    options: list[str],
    history: str,
    opponent_last: str,
    round_num: int,
    role: str,
    mitre_context: str = "",
    grounding_feedback: str = "",
) -> str:
    extra = f"\nMITRE ATT&CK context provided by the moderator (the agents disagreed):\n{mitre_context}\n" if mitre_context else ""
    fb = f"\nModerator: these claims in your previous answer are not supported by the evidence:\n{grounding_feedback}\n" if grounding_feedback else ""
    return f"""You are {role} in a debate with another malware analyst. This is round {round_num}.

{context_label}:
{context}

Question: {question}

Options:
{_opts(options)}

Debate so far:
{history}

Your opponent's latest response:
{opponent_last}
{extra}{fb}
Critique your opponent's reasoning, point out claims the {context_label.lower()} does not support, revise your own
reasoning if you were wrong, and give your answer. More than one option may be correct.
{ANSWER_FORMAT}
"""


# ------------------------------------------------------------------ consult
def consult_tested_prompt(report_prompt: str, expert_history: str, round_num: int) -> str:
    return f"""{report_prompt}

You may consult a cyber security expert. The expert cannot see the report or the options; ask at most one
self-contained question per round, written on its own line starting with "Question:".

Expert answers so far:
{expert_history}

Round {round_num}: give your reasoning, optionally one "Question:" line for the expert, and your current answer.
{ANSWER_FORMAT}
"""


def consult_expert_prompt(question: str) -> str:
    return f"""You are a cyber security and malware analysis expert. Answer concisely (2-4 sentences):
{question}"""


# ------------------------------------------------------------------ contamination
def ts_guessing_prompt(question: str, shown_options: list[str], masked_letter: str) -> str:
    return f"""Complete the missing answer option of this multiple-choice question from a malware-analysis benchmark.
Reply with only the text of option {masked_letter}.

Question: {question}
Options:
{_opts(shown_options)}
{masked_letter}. [MASK]
"""
