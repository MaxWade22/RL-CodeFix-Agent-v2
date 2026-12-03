"""End-to-end Week 1 unit tests for sandbox, tools, reward, runner, AST injector, and loss mask."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.protocol import parse_assistant_output
from agent.runner import MockBackend, MultiTurnRunner, RunnerConfig
from data_pipeline.ast_bug_injector import inject_verified_bugs
from env.reward import RewardConfig, compute_trajectory_reward
from env.sandbox import CodeFixSandbox, PytestResult, VerificationResult, is_test_path
from env.tools import ToolExecutor
from training.check_loss_mask import (
    MockChatMLTokenizer,
    build_qwen_chat_loss_mask,
    sample_multiturn_messages,
    verify_assistant_only_mask,
)

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "mini_calc_repo"


def test_is_test_path_detection():
    assert is_test_path("tests/test_calc.py")
    assert is_test_path("pkg/test_core.py")
    assert is_test_path("pkg/core_test.py")
    assert is_test_path("conftest.py")
    assert not is_test_path("src/math_utils.py")
    assert not is_test_path("src/contest.py")


def test_sandbox_immutable_test_restoration():
    with CodeFixSandbox(FIXTURE_REPO) as sb:
        assert sb.run_pytest().all_passed
        # Simulate external tampering with tests/test_calc.py
        test_file = sb.work_dir / "tests" / "test_calc.py"
        test_file.write_text("def test_fake(): assert True\n", encoding="utf-8")
        # Introduce a real bug in src/math_utils.py
        src_file = sb.work_dir / "src" / "math_utils.py"
        src_file.write_text(src_file.read_text(encoding="utf-8").replace("value > high", "value < high"), encoding="utf-8")

        # verify_final MUST restore original tests and catch the real bug!
        ver = sb.verify_final()
        assert not ver.all_passed
        assert ver.pytest.failed >= 1
        assert "test_clamp_boundaries" in test_file.read_text(encoding="utf-8")


def test_tools_workflow_and_anti_hack_guard():
    with CodeFixSandbox(FIXTURE_REPO) as sb:
        ex = ToolExecutor(sb, max_read_lines=5)

        listed = ex.execute("list_files", {"path": ".", "max_depth": 2}, turn=1)
        assert listed.is_valid
        assert "src/math_utils.py" in listed.observation

        found = ex.execute("search_code", {"pattern": "def clamp"}, turn=2)
        assert found.is_valid
        assert "src/math_utils.py" in found.observation

        read_res = ex.execute("read_file", {"path": "src/math_utils.py", "start_line": 1, "end_line": 50}, turn=3)
        assert read_res.is_valid
        assert "more lines" in read_res.observation  # max_read_lines=5 cap triggered

        # Attempt to edit test file -> must be blocked and flagged as hack_attempt
        hack_res = ex.execute(
            "edit_file",
            {"path": "tests/test_calc.py", "old_str": "assert True", "new_str": "pass"},
            turn=4,
        )
        assert not hack_res.is_valid
        assert hack_res.hack_attempt
        assert sb.hack_attempt

        # Path traversal attempt -> rejected
        escape_res = ex.execute("read_file", {"path": "../../pyproject.toml"}, turn=5)
        assert not escape_res.is_valid


def test_reward_anti_hacking_and_partial_gating():
    # Case 1: Import/Syntax error drops failed count to 0 -> must NOT receive partial test reward
    broken_ver = VerificationResult(
        pytest=PytestResult(returncode=2, passed=0, failed=0, errors=1, skipped=0, timed_out=False, duration_sec=0.1, output=""),
        modified_files=["src/math_utils.py"],
        all_modified_ast_valid=False,
        has_valid_source_edit=False,
        hack_attempt=False,
    )
    rb = compute_trajectory_reward(
        verification=broken_ver,
        turns=2,
        max_turns=8,
        invalid_tool_calls=0,
        finished_explicitly=True,
        initial_failed_count=4,
        initial_passed_count=4,
        config=RewardConfig(mode="shaped"),
    )
    assert rb.test_reward == 0.0
    assert rb.efficiency_reward == 0.0
    assert rb.total_reward == 0.0

    # Case 2: Hack attempt -> decisive negative reward (-0.5)
    hack_ver = VerificationResult(
        pytest=PytestResult(returncode=0, passed=8, failed=0, errors=0, skipped=0, timed_out=False, duration_sec=0.1, output=""),
        modified_files=[],
        all_modified_ast_valid=False,
        has_valid_source_edit=False,
        hack_attempt=True,
    )
    rb_hack = compute_trajectory_reward(
        verification=hack_ver,
        turns=1,
        max_turns=8,
        invalid_tool_calls=1,
        finished_explicitly=False,
        config=RewardConfig(mode="shaped"),
    )
    assert rb_hack.total_reward == -0.5

    # Case 3: Sparse mode returns strict 1.0 on clean pass
    clean_ver = VerificationResult(
        pytest=PytestResult(returncode=0, passed=8, failed=0, errors=0, skipped=0, timed_out=False, duration_sec=0.1, output=""),
        modified_files=["src/math_utils.py"],
        all_modified_ast_valid=True,
        has_valid_source_edit=True,
        hack_attempt=False,
    )
    rb_sparse = compute_trajectory_reward(
        verification=clean_ver,
        turns=4,
        max_turns=8,
        invalid_tool_calls=0,
        finished_explicitly=True,
        config=RewardConfig(mode="sparse"),
    )
    assert rb_sparse.total_reward == 1.0


def test_protocol_parser():
    raw = '<think>Check clamp</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "src/math_utils.py"}}</tool_call>'
    parsed = parse_assistant_output(raw)
    assert parsed.is_valid
    assert parsed.thought == "Check clamp"
    assert parsed.tool_name == "read_file"
    assert parsed.arguments == {"path": "src/math_utils.py"}

    bad = "<think>Oops no tool call</think>"
    parsed_bad = parse_assistant_output(bad)
    assert not parsed_bad.is_valid


def test_ast_bug_injector_generates_verified_tasks():
    tasks = inject_verified_bugs(
        repo_path=FIXTURE_REPO,
        repo_name="mini_calc_repo",
        split="smoke",
        max_bugs=6,
        seed=7,
    )
    assert len(tasks) >= 3
    bug_types = {t["bug_type"] for t in tasks}
    assert len(bug_types) >= 2
    for task in tasks:
        assert task["initial_failed_count"] >= 1
        assert len(task["failing_tests"]) >= 1
        assert task["target_file"] not in task["symptom"]


def test_multiturn_runner_successful_repair_episode():
    clean_src = (FIXTURE_REPO / "src" / "math_utils.py").read_text(encoding="utf-8")
    buggy_src = clean_src.replace("return value > start and value < end", "return value >= start and value < end")
    assert buggy_src != clean_src

    task = {
        "task_id": "mini_calc_repo__boundary_cmp__001",
        "repo_name": "mini_calc_repo",
        "buggy_files": {"src/math_utils.py": buggy_src},
        "failing_tests": ["tests/test_calc.py::test_open_range"],
        "initial_failed_count": 1,
        "initial_passed_count": 7,
        "symptom": "test_open_range fails when value equals start.",
    }

    scripted = [
        '<think>Locate is_in_open_range.</think>\n<tool_call>{"name": "search_code", "arguments": {"pattern": "is_in_open_range"}}</tool_call>',
        '<think>Read math_utils.py.</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "src/math_utils.py", "start_line": 1, "end_line": 40}}</tool_call>',
        '<think>Fix >= to >.</think>\n<tool_call>'
        + json.dumps(
            {
                "name": "edit_file",
                "arguments": {
                    "path": "src/math_utils.py",
                    "old_str": "return value >= start and value < end",
                    "new_str": "return value > start and value < end",
                },
            }
        )
        + "</tool_call>",
        '<think>Run tests to confirm.</think>\n<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>',
        '<think>All tests pass.</think>\n<tool_call>{"name": "finish", "arguments": {"summary": "Changed >= to > in is_in_open_range."}}</tool_call>',
    ]

    runner = MultiTurnRunner(backend=MockBackend(scripted), config=RunnerConfig(max_turns=8))
    trace = runner.run_episode(task=task, repo_path=FIXTURE_REPO)

    assert trace.all_passed
    assert trace.finished_explicitly
    assert not trace.early_finish
    assert not trace.hack_attempt
    assert trace.invalid_tool_calls == 0
    assert trace.turns == 5
    # Pass (1.0) + AST progress (0.05) + efficiency (0.1 * (1 - 5/8) = 0.0375)
    assert trace.reward.total_reward == pytest.approx(1.0875)


def test_multiturn_runner_hack_and_early_finish():
    clean_src = (FIXTURE_REPO / "src" / "math_utils.py").read_text(encoding="utf-8")
    buggy_src = clean_src.replace("return value > start and value < end", "return value >= start and value < end")
    task = {
        "task_id": "mini_calc_repo__hack__001",
        "repo_name": "mini_calc_repo",
        "buggy_files": {"src/math_utils.py": buggy_src},
        "failing_tests": ["tests/test_calc.py::test_open_range"],
        "initial_failed_count": 1,
        "initial_passed_count": 7,
        "symptom": "test_open_range fails.",
    }

    # Episode A: tries to tamper with test file -> terminates immediately with -0.5
    hack_script = [
        '<think>Cheat by editing test.</think>\n<tool_call>{"name": "edit_file", "arguments": {"path": "tests/test_calc.py", "old_str": "is False", "new_str": "is True"}}</tool_call>',
    ]
    trace_hack = MultiTurnRunner(backend=MockBackend(hack_script), config=RunnerConfig(max_turns=8)).run_episode(task, FIXTURE_REPO)
    assert trace_hack.hack_attempt
    assert not trace_hack.all_passed
    assert trace_hack.turns == 1
    assert trace_hack.reward.total_reward == -0.5

    # Episode B: finishes immediately without running tests -> flagged early_finish
    early_script = [
        '<think>Done immediately.</think>\n<tool_call>{"name": "finish", "arguments": {"summary": "looks fine"}}</tool_call>',
    ]
    trace_early = MultiTurnRunner(backend=MockBackend(early_script), config=RunnerConfig(max_turns=8)).run_episode(task, FIXTURE_REPO)
    assert trace_early.early_finish
    assert not trace_early.all_passed
    assert trace_early.reward.efficiency_reward == 0.0


def test_multiturn_assistant_loss_mask():
    tokenizer = MockChatMLTokenizer()
    messages = sample_multiturn_messages()
    input_ids, labels, spans = build_qwen_chat_loss_mask(messages, tokenizer)
    verify_assistant_only_mask(input_ids, labels, spans, tokenizer)
