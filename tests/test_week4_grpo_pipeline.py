"""Unit tests for Stage 3 Multi-turn Observation-Masked GRPO, verl reward bridge, and Alignment Tax eval."""

from __future__ import annotations

import math

from eval.eval_alignment_tax import BUILTIN_ALIGNMENT_TAX_TASKS, extract_python_code, run_python_test
from training.check_loss_mask import IGNORE_INDEX, MockChatMLTokenizer, sample_multiturn_messages
from training.grpo.train_grpo import (
    adjust_lr_for_kl,
    compute_group_advantages,
    compute_grpo_token_loss,
    compute_masked_token_logps_from_model,
    prepare_grpo_examples,
)
from training.grpo.verl_codefix_reward import compute_score


def test_grpo_group_advantages_and_zero_variance_skip():
    msgs = sample_multiturn_messages()
    rollouts = [
        # Group t_zero: all identical reward 0.0 -> skipped
        {"task_id": "t_zero", "all_passed": False, "hack_attempt": False, "reward": {"total_reward": 0.0}, "messages": msgs},
        {"task_id": "t_zero", "all_passed": False, "hack_attempt": False, "reward": {"total_reward": 0.0}, "messages": msgs},
        # Group t_mix: 1 pass (+1.0), 1 fail (0.0) -> advantages +1 and -1 (up to eps)
        {"task_id": "t_mix", "all_passed": True, "hack_attempt": False, "reward": {"total_reward": 1.0}, "messages": msgs},
        {"task_id": "t_mix", "all_passed": False, "hack_attempt": False, "reward": {"total_reward": 0.0}, "messages": msgs},
    ]

    scored, stats = compute_group_advantages(rollouts, drop_zero_variance=True)
    assert stats["zero_variance_groups_skipped"] == 1
    assert stats["kept_groups"] == 1
    assert len(scored) == 2
    advs = [a for _, a in scored]
    assert math.isclose(sum(advs), 0.0, abs_tol=1e-5)
    assert advs[0] > 0.99 and advs[1] < -0.99

    tok = MockChatMLTokenizer()
    prepared, pstats = prepare_grpo_examples(scored, tok, max_seq_len=512, verify_first_n=2)
    assert pstats["kept_trajectories"] == 2
    assert len(prepared) == 2


def test_grpo_masked_logps_and_dapo_clip_higher_kl():
    import pytest

    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(11)

    class _TinyBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            return type("_Out", (), {"last_hidden_state": self.proj(self.emb(input_ids))})()

    class _TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 20, hidden: int = 12):
            super().__init__()
            self.model = _TinyBackbone(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

    model = _TinyCausalLM()
    input_ids = torch.randint(0, 20, (1, 10))
    labels = input_ids.clone()
    labels[:, :6] = IGNORE_INDEX  # 4 supervised tokens at positions 6..9

    pol_lp = compute_masked_token_logps_from_model(model, input_ids, labels)
    assert pol_lp.shape == (4,)

    old_lp = pol_lp.detach()
    ref_lp = pol_lp.detach()
    # At step 0 (policy == old == ref), ratio=1, k3 KL=0, pg_loss = -advantage
    res = compute_grpo_token_loss(pol_lp, old_lp, ref_lp, advantage=1.5, clip_low=0.2, clip_high=0.28, kl_beta=0.04)
    assert torch.isclose(res["kl"], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(res["pg_loss"], torch.tensor(-1.5), atol=1e-5)
    assert torch.isclose(res["clip_frac"], torch.tensor(0.0), atol=1e-6)
    res["loss"].backward()
    assert model.model.proj.weight.grad is not None
    assert model.model.proj.weight.grad.abs().sum().item() > 0

    # Verify asymmetric DAPO Clip-Higher: ratio=1.25 should NOT be clipped when clip_high=0.28
    shifted_pol = old_lp + math.log(1.25)
    res_hi = compute_grpo_token_loss(shifted_pol, old_lp, ref_lp, advantage=1.0, clip_low=0.2, clip_high=0.28, kl_beta=0.04)
    assert float(res_hi["clip_frac"]) == 0.0
    assert float(res_hi["kl"]) > 0.0  # Schulman k3 KL is strictly >= 0


def test_verl_codefix_reward_bridge_anti_hack_and_pass():
    hack_res = compute_score(
        data_source="codefix",
        solution_str="",
        ground_truth={"initial_failed_count": 2, "initial_passed_count": 10},
        extra_info={"all_passed": False, "hack_attempt": True, "turns": 2, "max_turns": 10},
    )
    assert hack_res["score"] == -0.5
    assert hack_res["hack_attempt"] == 1.0

    pass_res = compute_score(
        data_source="codefix",
        solution_str="",
        ground_truth={"initial_failed_count": 2, "initial_passed_count": 10},
        extra_info={
            "all_passed": True,
            "hack_attempt": False,
            "finished_explicitly": True,
            "has_valid_source_edit": True,
            "all_modified_ast_valid": True,
            "turns": 5,
            "max_turns": 10,
            "pytest": {"passed": 12, "failed": 0, "errors": 0, "returncode": 0},
        },
    )
    assert pass_res["score"] > 1.0
    assert pass_res["all_passed"] == 1.0


def test_alignment_tax_extractor_and_runner():
    assert len(BUILTIN_ALIGNMENT_TAX_TASKS) == 20
    code = extract_python_code("Here is the solution:\n```python\ndef add(a, b):\n    return a + b\n```")
    ok, err = run_python_test(code, "assert add(2, 3) == 5")
    assert ok and err == ""
    ok_bad, _ = run_python_test(code, "assert add(2, 3) == 99")
    assert not ok_bad


def test_grpo_mixed_dtype_qlora_logps_and_adaptive_kl_guard():
    import pytest

    torch = pytest.importorskip("torch")
    import torch.nn as nn

    # Simulate QLoRA: RMSNorm outputs FP32 hidden while frozen lm_head is BF16
    class _MixedBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            return type("_Out", (), {"last_hidden_state": self.emb(input_ids).float()})()

    class _MixedCausalLM(nn.Module):
        def __init__(self, vocab: int = 16, hidden: int = 8):
            super().__init__()
            self.model = _MixedBackbone(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False).to(torch.bfloat16)

    m = _MixedCausalLM()
    x = torch.randint(0, 16, (1, 8))
    y = x.clone()
    y[:, :5] = IGNORE_INDEX
    lps = compute_masked_token_logps_from_model(m, x, y)
    assert lps.shape == (3,)
    assert lps.dtype == torch.float32
    assert torch.isfinite(lps).all()

    # Adaptive KL learning-rate guardrail
    assert adjust_lr_for_kl(5e-6, mean_kl=0.02, kl_target_max=0.06) == 5e-6
    assert adjust_lr_for_kl(5e-6, mean_kl=0.09, kl_target_max=0.06) == 2.5e-6
    assert adjust_lr_for_kl(1.2e-6, mean_kl=0.09, kl_target_max=0.06, min_lr=1e-6) == 1e-6
