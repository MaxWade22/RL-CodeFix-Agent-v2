"""verl-compatible custom reward function and multi-turn environment bridge.

Allows scaling the exact same RL-CodeFix sandbox & RLVR reward logic onto
multi-GPU ``verl`` clusters (e.g. 4xA100 80G / 4xH20) with zero reward drift
relative to our local single-GPU ``train_grpo.py`` trainer.
"""

from __future__ import annotations

from typing import Any, Dict

from env.reward import RewardConfig, compute_trajectory_reward
from env.sandbox import PytestResult, VerificationResult


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """verl ``custom_reward_function.name`` entrypoint.

    Expects ``extra_info`` populated by the multi-turn sandbox rollout worker with
    verified pytest & diff fields (never trusting raw model claims).
    """
    info = extra_info or {}
    reward_mode = str(info.get("reward_mode", "shaped"))
    max_turns = int(info.get("max_turns", 10))
    turns = int(info.get("turns", max_turns))
    invalid_calls = int(info.get("invalid_tool_calls", 0))
    finished_explicitly = bool(info.get("finished_explicitly", False))

    pytest_info = info.get("pytest") or {}
    ver = VerificationResult(
        pytest=PytestResult(
            returncode=int(pytest_info.get("returncode", 1)),
            passed=int(pytest_info.get("passed", 0)),
            failed=int(pytest_info.get("failed", 0)),
            errors=int(pytest_info.get("errors", 0)),
            skipped=int(pytest_info.get("skipped", 0)),
            timed_out=bool(pytest_info.get("timed_out", False)),
            duration_sec=float(pytest_info.get("duration_sec", 0.0)),
            output=str(pytest_info.get("output", "")),
        ),
        modified_files=list(info.get("modified_files") or []),
        all_modified_ast_valid=bool(info.get("all_modified_ast_valid", True)),
        has_valid_source_edit=bool(info.get("has_valid_source_edit", False)),
        patch_added_lines=int(info.get("patch_added_lines", 0)),
        patch_removed_lines=int(info.get("patch_removed_lines", 0)),
        unified_diff=str(info.get("unified_diff", "")),
        hack_attempt=bool(info.get("hack_attempt", False)),
    )

    bd = compute_trajectory_reward(
        verification=ver,
        turns=turns,
        max_turns=max_turns,
        invalid_tool_calls=invalid_calls,
        finished_explicitly=finished_explicitly,
        initial_failed_count=int(ground_truth.get("initial_failed_count", 0)),
        initial_passed_count=int(ground_truth.get("initial_passed_count", 0)),
        config=RewardConfig(mode=reward_mode),
    )
    return {
        "score": float(bd.total_reward),
        "all_passed": float(1.0 if ver.all_passed else 0.0),
        "hack_attempt": float(1.0 if ver.hack_attempt else 0.0),
        "test_reward": float(bd.test_reward),
        "progress_reward": float(bd.progress_reward),
        "efficiency_reward": float(bd.efficiency_reward),
        "invalid_penalty": float(bd.invalid_penalty),
        "hack_penalty": float(bd.hack_penalty),
    }
