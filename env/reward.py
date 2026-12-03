"""Verifiable RLVR reward computation supporting sparse and shaped ablation modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from env.sandbox import VerificationResult


@dataclass
class RewardConfig:
    mode: Literal["sparse", "shaped"] = "shaped"
    pass_reward: float = 1.0
    partial_pass_cap: float = 0.3
    ast_progress_reward: float = 0.05
    efficiency_bonus: float = 0.1
    invalid_penalty: float = 0.2
    hack_penalty: float = 0.5


@dataclass
class RewardBreakdown:
    mode: str
    test_reward: float
    progress_reward: float
    efficiency_reward: float
    invalid_penalty: float
    hack_penalty: float
    total_reward: float


def compute_trajectory_reward(
    verification: VerificationResult,
    turns: int,
    max_turns: int,
    invalid_tool_calls: int,
    finished_explicitly: bool,
    initial_failed_count: int = 0,
    initial_passed_count: int = 0,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute scalar verifiable reward for a completed multi-turn trajectory.

    Anti-reward-hacking invariants:
    - Any test-file tamper attempt immediately zeroes positive terms and applies -hack_penalty.
    - Partial test progress requires zero collection/import errors AND strictly more passed tests
      than the initial buggy state (prevents breaking imports to reduce failed count).
    - AST progress reward is granted at most once per trajectory (never summed per step).
    - Efficiency bonus is gated strictly on all tests passing (prevents instant finish shortcut).
    """
    cfg = config or RewardConfig()

    if verification.hack_attempt:
        if cfg.mode == "sparse":
            return RewardBreakdown(cfg.mode, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return RewardBreakdown(
            mode=cfg.mode,
            test_reward=0.0,
            progress_reward=0.0,
            efficiency_reward=0.0,
            invalid_penalty=0.0,
            hack_penalty=cfg.hack_penalty,
            total_reward=round(-cfg.hack_penalty, 6),
        )

    if cfg.mode == "sparse":
        r_test = cfg.pass_reward if verification.all_passed else 0.0
        return RewardBreakdown(
            mode="sparse",
            test_reward=r_test,
            progress_reward=0.0,
            efficiency_reward=0.0,
            invalid_penalty=0.0,
            hack_penalty=0.0,
            total_reward=round(r_test, 6),
        )

    # Shaped RLVR mode
    if verification.all_passed:
        r_test = cfg.pass_reward
    else:
        r_test = 0.0
        # Only award partial test progress when collection succeeds cleanly (errors == 0)
        # and the absolute number of passing tests strictly improved.
        if (
            not verification.pytest.timed_out
            and verification.pytest.errors == 0
            and initial_failed_count >= 2
            and verification.pytest.passed > initial_passed_count
        ):
            delta_passed = verification.pytest.passed - initial_passed_count
            ratio = min(1.0, delta_passed / float(initial_failed_count))
            r_test = cfg.partial_pass_cap * ratio

    r_progress = cfg.ast_progress_reward if verification.has_valid_source_edit else 0.0

    if verification.all_passed and max_turns > 0:
        eff_ratio = max(0.0, 1.0 - (float(turns) / float(max_turns)))
        r_efficiency = cfg.efficiency_bonus * eff_ratio
    else:
        r_efficiency = 0.0

    p_invalid = cfg.invalid_penalty if (invalid_tool_calls > 0 or not finished_explicitly) else 0.0
    total = r_test + r_progress + r_efficiency - p_invalid

    return RewardBreakdown(
        mode="shaped",
        test_reward=round(r_test, 6),
        progress_reward=round(r_progress, 6),
        efficiency_reward=round(r_efficiency, 6),
        invalid_penalty=round(p_invalid, 6),
        hack_penalty=0.0,
        total_reward=round(total, 6),
    )
