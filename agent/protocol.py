"""Qwen2.5-Coder native tool-calling prompt template and robust output parser."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from env.tools import TOOL_SCHEMAS

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def build_system_prompt() -> str:
    """Build the system prompt embedding all 6 tool schemas and hard safety rules."""
    tools_desc = json.dumps(TOOL_SCHEMAS, ensure_ascii=False, indent=2)
    return (
        "You are an autonomous Python software engineering agent tasked with fixing bugs in a repository.\n"
        "You must interact with the repository ONLY through the following 6 tools:\n"
        f"{tools_desc}\n\n"
        "Rules:\n"
        "1. Think step-by-step inside <think>...</think> (keep each thought concise, 2-4 sentences grounded in observed code/errors), "
        "then emit exactly ONE tool call inside <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.\n"
        "2. Always inspect relevant source files with list_files / search_code / read_file before editing—never guess blindly.\n"
        "3. Use edit_file with a unique exact old_str snippet. NEVER modify any test file.\n"
        "4. Always verify your fix using run_tests before calling finish.\n"
        "5. Keep changes minimal, clean, and targeted to the root cause."
    )


SYSTEM_PROMPT = build_system_prompt()


@dataclass
class ParsedAction:
    thought: str
    tool_name: Optional[str]
    arguments: Optional[Dict[str, Any]]
    is_valid: bool
    error: str = ""
    raw_text: str = ""


def _parse_tool_payload(payload_str: str, thought: str, raw_text: str) -> ParsedAction:
    try:
        obj = json.loads(payload_str)
    except json.JSONDecodeError as exc:
        return ParsedAction(
            thought=thought,
            tool_name=None,
            arguments=None,
            is_valid=False,
            error=f"Invalid JSON inside tool call: {exc}",
            raw_text=raw_text,
        )

    if not isinstance(obj, dict):
        return ParsedAction(
            thought=thought,
            tool_name=None,
            arguments=None,
            is_valid=False,
            error="Tool call payload must be a JSON object with 'name' and 'arguments'.",
            raw_text=raw_text,
        )

    name = obj.get("name")
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            return ParsedAction(
                thought=thought,
                tool_name=str(name) if name else None,
                arguments=None,
                is_valid=False,
                error=f"'arguments' string is not valid JSON: {exc}",
                raw_text=raw_text,
            )

    if not isinstance(name, str) or not name.strip():
        return ParsedAction(
            thought=thought,
            tool_name=None,
            arguments=None,
            is_valid=False,
            error="Tool call object missing non-empty string field 'name'.",
            raw_text=raw_text,
        )
    if not isinstance(args, dict):
        return ParsedAction(
            thought=thought,
            tool_name=name,
            arguments=None,
            is_valid=False,
            error="Tool call field 'arguments' must be a JSON object.",
            raw_text=raw_text,
        )

    return ParsedAction(
        thought=thought,
        tool_name=name.strip(),
        arguments=args,
        is_valid=True,
        raw_text=raw_text,
    )


def parse_assistant_output(raw_text: str) -> ParsedAction:
    """Parse <think> and <tool_call> from assistant response text."""
    text = raw_text or ""
    think_match = _THINK_RE.search(text)
    thought = think_match.group(1).strip() if think_match else ""

    call_match = _TOOL_CALL_RE.search(text)
    if call_match:
        return _parse_tool_payload(call_match.group(1).strip(), thought, text)

    # Graceful fallback for base models emitting fenced JSON before SFT.
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        return _parse_tool_payload(fence_match.group(1).strip(), thought, text)

    return ParsedAction(
        thought=thought,
        tool_name=None,
        arguments=None,
        is_valid=False,
        error="No <tool_call>{...}</tool_call> block found in assistant response.",
        raw_text=text,
    )


def format_issue_prompt(task: Dict[str, Any]) -> str:
    """Build the initial user issue prompt without leaking gold file paths or patch answers."""
    repo_name = task.get("repo_name", "unknown_repo")
    failing_tests: List[str] = task.get("failing_tests") or []
    symptom = task.get("symptom", "Unit tests are failing. Diagnose and fix the bug.")
    tests_block = "\n".join(f"- {t}" for t in failing_tests) if failing_tests else "- (run run_tests to inspect)"

    return (
        f"Repository: {repo_name}\n"
        f"Task ID: {task.get('task_id', 'unknown')}\n\n"
        f"Observed Issue / Symptom:\n{symptom}\n\n"
        f"Reported Failing Tests:\n{tests_block}\n\n"
        "Please locate the root cause using the tools, apply a minimal fix to the source code "
        "(never edit test files), verify with run_tests, and call finish."
    )


def format_tool_response(tool_name: str, observation: str) -> str:
    """Wrap tool output into Qwen-compatible tool_response message text."""
    return f"<tool_response>\n[tool: {tool_name}]\n{observation}\n</tool_response>"
