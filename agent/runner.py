"""Multi-turn code-fixing agent loop with vLLM OpenAI-compatible client and trace logging."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from agent.protocol import (
    SYSTEM_PROMPT,
    format_issue_prompt,
    format_tool_response,
    parse_assistant_output,
)
from env.reward import RewardBreakdown, RewardConfig, compute_trajectory_reward
from env.sandbox import CodeFixSandbox, VerificationResult
from env.tools import TOOL_SCHEMAS, ToolCallRecord, ToolExecutor


class ModelBackend(Protocol):
    """Abstract chat completion backend for local mock testing or vLLM serving."""

    def generate(self, messages: List[Dict[str, str]]) -> str:
        ...


class OpenAICompatBackend:
    """Zero-dependency HTTP client for vLLM / SGLang OpenAI-compatible chat completions."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_sec: int = 120,
        max_retries: int = 3,
        use_native_tools: bool = False,
        max_thought_chars: int = 800,
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.use_native_tools = use_native_tools
        self.max_thought_chars = max_thought_chars
        # Preserve exact per-turn reasoning_content for thinking-mode APIs (e.g. DeepSeek V4.1)
        # that require passing reasoning_content back on subsequent tool turns.
        self._reasoning_by_assistant_idx: Dict[int, str] = {}

    def _build_wire_messages(self, messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        if not self.use_native_tools:
            return [
                {"role": ("user" if m["role"] == "tool" else m["role"]), "content": m["content"]}
                for m in messages
            ]

        wire: List[Dict[str, Any]] = []
        call_counter = 0
        assistant_idx = 0
        last_call_id: Optional[str] = None
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role in {"system", "user"}:
                wire.append({"role": role, "content": content})
            elif role == "assistant":
                parsed = parse_assistant_output(content)
                exact_reasoning = self._reasoning_by_assistant_idx.get(assistant_idx)
                assistant_idx += 1
                if parsed.is_valid and parsed.tool_name and parsed.arguments is not None:
                    call_counter += 1
                    last_call_id = f"call_{call_counter}"
                    entry: Dict[str, Any] = {
                        "role": "assistant",
                        "content": "" if exact_reasoning is not None else (parsed.thought or ""),
                        "tool_calls": [
                            {
                                "id": last_call_id,
                                "type": "function",
                                "function": {
                                    "name": parsed.tool_name,
                                    "arguments": json.dumps(parsed.arguments, ensure_ascii=False),
                                },
                            }
                        ],
                    }
                    if exact_reasoning is not None:
                        entry["reasoning_content"] = exact_reasoning
                    wire.append(entry)
                else:
                    last_call_id = None
                    entry = {"role": "assistant", "content": content}
                    if exact_reasoning is not None:
                        entry["reasoning_content"] = exact_reasoning
                    wire.append(entry)
            elif role == "tool":
                if last_call_id is not None:
                    wire.append({"role": "tool", "tool_call_id": last_call_id, "content": content})
                    last_call_id = None
                else:
                    wire.append({"role": "user", "content": content})
        return wire

    def generate(self, messages: List[Dict[str, str]]) -> str:
        wire_messages = self._build_wire_messages(messages)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.use_native_tools:
            payload["tools"] = TOOL_SCHEMAS
            payload["tool_choice"] = "auto"

        data = json.dumps(payload).encode("utf-8")

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(
                self.endpoint,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"API HTTP {exc.code}: {detail[:400]}")
                # Graceful context-window recovery for vLLM: auto-shrink max_tokens if prompt is near max_model_len.
                if exc.code == 400 and "maximum context length is" in detail and attempt < self.max_retries:
                    import re

                    m = re.search(r"maximum context length is (\d+) tokens.*?has (\d+) input tokens", detail)
                    if m:
                        max_ctx, inp_toks = int(m.group(1)), int(m.group(2))
                        avail = max_ctx - inp_toks - 16
                        if avail >= 64:
                            payload["max_tokens"] = avail
                            data = json.dumps(payload).encode("utf-8")
                            continue
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(2.0 * attempt)
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = RuntimeError(f"API network error ({type(exc).__name__}): {exc}")
                if attempt < self.max_retries:
                    time.sleep(2.0 * attempt)
                    continue
                raise last_err from exc
        else:  # pragma: no cover
            raise RuntimeError(f"API failed after {self.max_retries} attempts: {last_err}")

        msg = body["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        tool_calls = msg.get("tool_calls")

        if "reasoning_content" in msg and msg["reasoning_content"] is not None:
            current_assistant_idx = sum(1 for m in messages if m["role"] == "assistant")
            self._reasoning_by_assistant_idx[current_assistant_idx] = str(msg["reasoning_content"])

        # Canonicalize native OpenAI tool_calls into <think>...</think>\n<tool_call>{...}</tool_call>
        # so teacher traces match the Qwen2.5-Coder SFT format with zero provider-specific markup.
        if tool_calls:
            first = tool_calls[0]["function"]
            raw_args = first.get("arguments", "{}")
            try:
                args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args_obj = raw_args
            call_json = json.dumps({"name": first["name"], "arguments": args_obj}, ensure_ascii=False)
            thought_src = content or reasoning
            # Strip any accidental <think> wrapper before re-wrapping cleanly.
            thought_clean = thought_src.replace("<think>", "").replace("</think>", "").strip()
            if len(thought_clean) > self.max_thought_chars:
                thought_clean = thought_clean[: self.max_thought_chars].rstrip() + "..."
            if thought_clean:
                return f"<think>\n{thought_clean}\n</think>\n<tool_call>\n{call_json}\n</tool_call>"
            return f"<tool_call>\n{call_json}\n</tool_call>"

        return content


class MockBackend:
    """Deterministic scripted backend for local unit testing."""

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def generate(self, messages: List[Dict[str, str]]) -> str:
        if self._idx >= len(self._responses):
            return '<think>Done.</think>\n<tool_call>{"name": "finish", "arguments": {"summary": "done"}}</tool_call>'
        out = self._responses[self._idx]
        self._idx += 1
        return out


@dataclass
class RunnerConfig:
    max_turns: int = 8
    max_consecutive_duplicates: int = 2
    terminate_on_hack: bool = True
    prefer_tmpfs: bool = True
    pytest_timeout_sec: int = 10
    max_read_lines: int = 120
    max_search_results: int = 30
    max_test_output_lines: int = 80
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class EpisodeTrace:
    task_id: str
    repo_name: str
    messages: List[Dict[str, str]]
    tool_calls: List[ToolCallRecord]
    turns: int
    invalid_tool_calls: int
    finished_explicitly: bool
    early_finish: bool
    hack_attempt: bool
    all_passed: bool
    verification: VerificationResult
    reward: RewardBreakdown

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "repo_name": self.repo_name,
            "messages": self.messages,
            "tool_calls": [asdict(r) for r in self.tool_calls],
            "turns": self.turns,
            "invalid_tool_calls": self.invalid_tool_calls,
            "finished_explicitly": self.finished_explicitly,
            "early_finish": self.early_finish,
            "hack_attempt": self.hack_attempt,
            "all_passed": self.all_passed,
            "verification": {
                "all_passed": self.verification.all_passed,
                "pytest": asdict(self.verification.pytest),
                "modified_files": self.verification.modified_files,
                "all_modified_ast_valid": self.verification.all_modified_ast_valid,
                "has_valid_source_edit": self.verification.has_valid_source_edit,
                "patch_added_lines": self.verification.patch_added_lines,
                "patch_removed_lines": self.verification.patch_removed_lines,
                "unified_diff": self.verification.unified_diff,
                "hack_attempt": self.verification.hack_attempt,
            },
            "reward": asdict(self.reward),
        }


class MultiTurnRunner:
    """Orchestrates multi-turn interaction between a ModelBackend and CodeFixSandbox."""

    def __init__(self, backend: ModelBackend, config: Optional[RunnerConfig] = None) -> None:
        self.backend = backend
        self.config = config or RunnerConfig()

    def run_episode(self, task: Dict[str, Any], repo_path: str | Path) -> EpisodeTrace:
        cfg = self.config
        task_id = str(task.get("task_id", "unknown"))
        repo_name = str(task.get("repo_name", Path(repo_path).name))
        buggy_files = task.get("buggy_files") or {}
        test_target = str(task.get("test_target", "") or "")

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_issue_prompt(task)},
        ]

        invalid_tool_calls = 0
        turns = 0
        last_call_signature: Optional[str] = None
        consecutive_dup_count = 0
        ran_tests_before_finish = False
        last_run_tests_passed = False

        with CodeFixSandbox(
            repo_path=repo_path,
            prefer_tmpfs=cfg.prefer_tmpfs,
            pytest_timeout_sec=cfg.pytest_timeout_sec,
            max_test_output_lines=cfg.max_test_output_lines,
            test_target=test_target,
            initial_files_override=buggy_files,
        ) as sandbox:
            executor = ToolExecutor(
                sandbox=sandbox,
                max_read_lines=cfg.max_read_lines,
                max_search_results=cfg.max_search_results,
            )

            for turn in range(1, cfg.max_turns + 1):
                turns = turn
                assistant_text = self.backend.generate(messages)
                messages.append({"role": "assistant", "content": assistant_text})

                parsed = parse_assistant_output(assistant_text)
                if not parsed.is_valid or parsed.tool_name is None or parsed.arguments is None:
                    invalid_tool_calls += 1
                    err_obs = (
                        f"FORMAT ERROR: {parsed.error}\n"
                        'Please output a valid <tool_call>{"name": "...", "arguments": {...}}</tool_call>.'
                    )
                    messages.append({"role": "tool", "content": format_tool_response("parser", err_obs)})
                    continue

                sig = f"{parsed.tool_name}:{json.dumps(parsed.arguments, sort_keys=True, ensure_ascii=False)}"
                if sig == last_call_signature:
                    consecutive_dup_count += 1
                else:
                    last_call_signature = sig
                    consecutive_dup_count = 1

                exec_res = executor.execute(parsed.tool_name, parsed.arguments, turn=turn)
                if not exec_res.is_valid:
                    invalid_tool_calls += 1

                if parsed.tool_name == "run_tests" and exec_res.is_valid:
                    ran_tests_before_finish = True
                    last_run_tests_passed = "Pytest status: ALL PASSED" in exec_res.observation

                obs_text = exec_res.observation
                if consecutive_dup_count >= cfg.max_consecutive_duplicates and not exec_res.finished:
                    obs_text += (
                        "\nWARNING: You repeated the exact same tool call consecutively. "
                        "Avoid looping; try a different file, search pattern, or edit."
                    )

                messages.append({"role": "tool", "content": format_tool_response(parsed.tool_name, obs_text)})

                if exec_res.hack_attempt and cfg.terminate_on_hack:
                    break
                if exec_res.finished:
                    break

            verification = sandbox.verify_final()
            early_finish = executor.finished and (
                (not verification.all_passed) and (not ran_tests_before_finish or not last_run_tests_passed)
            )

            reward = compute_trajectory_reward(
                verification=verification,
                turns=turns,
                max_turns=cfg.max_turns,
                invalid_tool_calls=invalid_tool_calls,
                finished_explicitly=executor.finished,
                initial_failed_count=int(task.get("initial_failed_count", 0)),
                initial_passed_count=int(task.get("initial_passed_count", 0)),
                config=cfg.reward,
            )

            return EpisodeTrace(
                task_id=task_id,
                repo_name=repo_name,
                messages=messages,
                tool_calls=executor.records,
                turns=turns,
                invalid_tool_calls=invalid_tool_calls,
                finished_explicitly=executor.finished,
                early_finish=early_finish,
                hack_attempt=verification.hack_attempt,
                all_passed=verification.all_passed,
                verification=verification,
                reward=reward,
            )
