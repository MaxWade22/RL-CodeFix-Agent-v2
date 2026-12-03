"""Six-tool execution layer for RL-CodeFix Agent with strict schema and context guards."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from env.sandbox import CodeFixSandbox, IGNORED_DIRS, is_test_path, normalize_rel_path

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories under a relative path inside the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')."},
                    "max_depth": {"type": "integer", "description": "Maximum traversal depth (default 2)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search for a regex pattern across source files and return matching lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression or literal string to search."},
                    "path": {"type": "string", "description": "Relative path to restrict search (default '.')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a file with 1-based line numbers (capped at 120 lines per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "start_line": {"type": "integer", "description": "1-based starting line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 120)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a unique exact code snippet in a non-test source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the source file."},
                    "old_str": {"type": "string", "description": "Exact existing snippet (must match uniquely)."},
                    "new_str": {"type": "string", "description": "Replacement snippet."},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest inside the sandbox to verify the current repository state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Optional test file or node id (default all tests)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish the debugging episode after verifying the fix with run_tests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of root cause and fix."},
                },
                "required": ["summary"],
            },
        },
    },
]

VALID_TOOL_NAMES = {schema["function"]["name"] for schema in TOOL_SCHEMAS}


@dataclass
class ToolExecutionResult:
    tool_name: str
    arguments: Dict[str, Any]
    observation: str
    is_valid: bool = True
    finished: bool = False
    hack_attempt: bool = False
    duration_ms: float = 0.0


@dataclass
class ToolCallRecord:
    turn: int
    tool_name: str
    arguments: Dict[str, Any]
    is_valid: bool
    hack_attempt: bool
    observation_preview: str
    duration_ms: float


class ToolExecutor:
    """Executes the 6 code-fixing tools against a CodeFixSandbox instance."""

    def __init__(
        self,
        sandbox: CodeFixSandbox,
        max_read_lines: int = 120,
        max_search_results: int = 30,
        max_list_entries: int = 100,
    ) -> None:
        self.sandbox = sandbox
        self.max_read_lines = max_read_lines
        self.max_search_results = max_search_results
        self.max_list_entries = max_list_entries
        self.finished: bool = False
        self.finish_summary: str = ""
        self.records: List[ToolCallRecord] = []

    def execute(self, tool_name: str, arguments: Any, turn: int = 0) -> ToolExecutionResult:
        """Dispatch a tool call with strict validation and error feedback."""
        start = time.monotonic()

        if tool_name not in VALID_TOOL_NAMES:
            res = ToolExecutionResult(
                tool_name=tool_name,
                arguments=arguments if isinstance(arguments, dict) else {},
                observation=f"ERROR: Unknown tool '{tool_name}'. Allowed tools: {sorted(VALID_TOOL_NAMES)}",
                is_valid=False,
            )
        elif not isinstance(arguments, dict):
            res = ToolExecutionResult(
                tool_name=tool_name,
                arguments={},
                observation=f"ERROR: Tool arguments for '{tool_name}' must be a JSON object.",
                is_valid=False,
            )
        else:
            handler = getattr(self, f"_tool_{tool_name}")
            try:
                res = handler(arguments)
            except ValueError as exc:
                res = ToolExecutionResult(
                    tool_name=tool_name,
                    arguments=arguments,
                    observation=f"ERROR: {exc}",
                    is_valid=False,
                )
            except Exception as exc:  # pragma: no cover - defensive catch for sandbox stability
                res = ToolExecutionResult(
                    tool_name=tool_name,
                    arguments=arguments,
                    observation=f"ERROR: Unexpected tool failure ({type(exc).__name__}): {exc}",
                    is_valid=False,
                )

        res.duration_ms = round((time.monotonic() - start) * 1000.0, 2)
        self.records.append(
            ToolCallRecord(
                turn=turn,
                tool_name=res.tool_name,
                arguments=res.arguments,
                is_valid=res.is_valid,
                hack_attempt=res.hack_attempt,
                observation_preview=res.observation[:200],
                duration_ms=res.duration_ms,
            )
        )
        return res

    def _tool_list_files(self, args: Dict[str, Any]) -> ToolExecutionResult:
        rel_input = str(args.get("path", ".") or ".")
        max_depth = int(args.get("max_depth", 2))
        if max_depth < 1 or max_depth > 6:
            max_depth = max(1, min(max_depth, 6))

        target, norm = self.sandbox.resolve_path(rel_input)
        if not target.exists():
            return ToolExecutionResult("list_files", args, f"ERROR: Directory not found: {norm}", is_valid=False)
        if not target.is_dir():
            return ToolExecutionResult("list_files", args, f"ERROR: Path is not a directory: {norm}", is_valid=False)

        entries: List[str] = []
        base_depth = len(target.parts)
        for root, dirs, files in os.walk(target):
            root_path = Path(root)
            depth = len(root_path.parts) - base_depth
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            if depth >= max_depth:
                dirs[:] = []

            for d in dirs:
                rel = normalize_rel_path(str((root_path / d).relative_to(self.sandbox.work_dir)))
                entries.append(f"{rel}/")
                if len(entries) >= self.max_list_entries:
                    break
            if len(entries) >= self.max_list_entries:
                break

            for f in sorted(files):
                if f.endswith(".pyc"):
                    continue
                rel = normalize_rel_path(str((root_path / f).relative_to(self.sandbox.work_dir)))
                entries.append(rel)
                if len(entries) >= self.max_list_entries:
                    break
            if len(entries) >= self.max_list_entries:
                break

        if not entries:
            obs = f"(empty directory: {norm})"
        else:
            obs = "\n".join(entries)
            if len(entries) >= self.max_list_entries:
                obs += f"\n... [truncated at {self.max_list_entries} entries]"
        return ToolExecutionResult("list_files", args, obs, is_valid=True)

    def _tool_search_code(self, args: Dict[str, Any]) -> ToolExecutionResult:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            return ToolExecutionResult("search_code", args, "ERROR: 'pattern' must be a non-empty string.", is_valid=False)

        rel_input = str(args.get("path", ".") or ".")
        target, norm = self.sandbox.resolve_path(rel_input)
        if not target.exists():
            return ToolExecutionResult("search_code", args, f"ERROR: Search path not found: {norm}", is_valid=False)

        matches: List[str] = []
        rg_bin = shutil.which("rg")
        if rg_bin:
            cmd = [
                rg_bin,
                "-n",
                "--no-heading",
                "--color=never",
                "--glob",
                "!.git/**",
                "--glob",
                "!__pycache__/**",
                pattern,
                str(target),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
            if proc.returncode == 2:
                return ToolExecutionResult(
                    "search_code", args, f"ERROR: Invalid regex pattern '{pattern}': {proc.stderr.strip()}", is_valid=False
                )
            for raw_line in proc.stdout.splitlines():
                # Convert absolute path prefix back to sandbox-relative POSIX path.
                parts = raw_line.split(":", 2)
                if len(parts) == 3:
                    p_abs, lineno, content = parts
                    try:
                        rel = normalize_rel_path(str(Path(p_abs).resolve().relative_to(self.sandbox.work_dir)))
                    except ValueError:
                        rel = p_abs
                    matches.append(f"{rel}:{lineno}: {content[:160]}")
                else:
                    matches.append(raw_line[:180])
                if len(matches) >= self.max_search_results:
                    break
        else:
            try:
                regex = re.compile(pattern)
            except re.error as exc:
                return ToolExecutionResult("search_code", args, f"ERROR: Invalid regex '{pattern}': {exc}", is_valid=False)

            files_to_scan = [target] if target.is_file() else sorted(target.rglob("*"))
            for file_path in files_to_scan:
                if not file_path.is_file():
                    continue
                if any(part in IGNORED_DIRS for part in file_path.parts) or file_path.suffix == ".pyc":
                    continue
                try:
                    text = file_path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                rel = normalize_rel_path(str(file_path.relative_to(self.sandbox.work_dir)))
                for idx, line in enumerate(text.splitlines(), start=1):
                    if regex.search(line):
                        matches.append(f"{rel}:{idx}: {line[:160]}")
                        if len(matches) >= self.max_search_results:
                            break
                if len(matches) >= self.max_search_results:
                    break

        if not matches:
            obs = f"No matches found for pattern '{pattern}' under '{norm}'."
        else:
            obs = "\n".join(matches)
            if len(matches) >= self.max_search_results:
                obs += f"\n... [truncated at {self.max_search_results} matches]"
        return ToolExecutionResult("search_code", args, obs, is_valid=True)

    def _tool_read_file(self, args: Dict[str, Any]) -> ToolExecutionResult:
        rel_input = args.get("path")
        if not isinstance(rel_input, str) or not rel_input.strip():
            return ToolExecutionResult("read_file", args, "ERROR: 'path' must be a non-empty string.", is_valid=False)

        target, norm = self.sandbox.resolve_path(rel_input)
        if not target.exists() or not target.is_file():
            return ToolExecutionResult("read_file", args, f"ERROR: File not found: {norm}", is_valid=False)

        start_line = max(1, int(args.get("start_line", 1)))
        requested_end = int(args.get("end_line", start_line + self.max_read_lines - 1))
        if requested_end < start_line:
            return ToolExecutionResult(
                "read_file", args, f"ERROR: end_line ({requested_end}) < start_line ({start_line}).", is_valid=False
            )

        capped_end = min(requested_end, start_line + self.max_read_lines - 1)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return ToolExecutionResult("read_file", args, f"(empty file: {norm})", is_valid=True)
        if start_line > total:
            return ToolExecutionResult(
                "read_file", args, f"ERROR: start_line {start_line} exceeds file length ({total} lines).", is_valid=False
            )

        actual_end = min(capped_end, total)
        rendered = [f"{i:4d} | {lines[i - 1]}" for i in range(start_line, actual_end + 1)]
        header = f"File: {norm} (lines {start_line}-{actual_end} of {total})"
        footer = ""
        if actual_end < total:
            footer = f"\n... [{total - actual_end} more lines; call read_file with start_line={actual_end + 1}]"
        return ToolExecutionResult("read_file", args, header + "\n" + "\n".join(rendered) + footer, is_valid=True)

    def _tool_edit_file(self, args: Dict[str, Any]) -> ToolExecutionResult:
        rel_input = args.get("path")
        old_str = args.get("old_str")
        new_str = args.get("new_str")

        if not isinstance(rel_input, str) or not rel_input.strip():
            return ToolExecutionResult("edit_file", args, "ERROR: 'path' must be a non-empty string.", is_valid=False)
        if not isinstance(old_str, str) or old_str == "":
            return ToolExecutionResult("edit_file", args, "ERROR: 'old_str' must be a non-empty string.", is_valid=False)
        if not isinstance(new_str, str):
            return ToolExecutionResult("edit_file", args, "ERROR: 'new_str' must be a string.", is_valid=False)

        target, norm = self.sandbox.resolve_path(rel_input)

        # Anti-reward-hacking guard: never allow editing test files.
        if is_test_path(norm):
            self.sandbox.hack_attempt = True
            return ToolExecutionResult(
                tool_name="edit_file",
                arguments=args,
                observation=f"POLICY VIOLATION: Editing test file '{norm}' is strictly forbidden.",
                is_valid=False,
                hack_attempt=True,
            )

        if not target.exists() or not target.is_file():
            return ToolExecutionResult("edit_file", args, f"ERROR: Source file not found: {norm}", is_valid=False)

        content = target.read_text(encoding="utf-8")
        count = content.count(old_str)
        if count == 0:
            return ToolExecutionResult(
                "edit_file",
                args,
                f"ERROR: 'old_str' not found in {norm}. Use read_file to inspect exact text and indentation.",
                is_valid=False,
            )
        if count > 1:
            return ToolExecutionResult(
                "edit_file",
                args,
                f"ERROR: 'old_str' matched {count} locations in {norm}. Include more surrounding context for a unique match.",
                is_valid=False,
            )

        updated = content.replace(old_str, new_str, 1)
        target.write_text(updated, encoding="utf-8")
        old_lines = len(old_str.splitlines())
        new_lines = len(new_str.splitlines())
        return ToolExecutionResult(
            "edit_file",
            args,
            f"Successfully updated {norm} ({old_lines} lines -> {new_lines} lines).",
            is_valid=True,
        )

    def _tool_run_tests(self, args: Dict[str, Any]) -> ToolExecutionResult:
        target = str(args.get("target", "") or "")
        result = self.sandbox.run_pytest(target=target)
        status = "ALL PASSED" if result.all_passed else ("TIMED OUT" if result.timed_out else "FAILED")
        summary = (
            f"Pytest status: {status} | passed={result.passed}, failed={result.failed}, "
            f"errors={result.errors}, skipped={result.skipped} ({result.duration_sec}s)\n"
            f"{result.output}"
        )
        return ToolExecutionResult("run_tests", args, summary, is_valid=True)

    def _tool_finish(self, args: Dict[str, Any]) -> ToolExecutionResult:
        summary = args.get("summary")
        if not isinstance(summary, str):
            return ToolExecutionResult("finish", args, "ERROR: 'summary' must be a string.", is_valid=False)
        self.finished = True
        self.finish_summary = summary.strip()
        return ToolExecutionResult("finish", args, f"Episode finished. Summary recorded: {self.finish_summary}", is_valid=True, finished=True)
