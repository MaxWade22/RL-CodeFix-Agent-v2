"""Unit tests for Stage 2 Pass@K difficulty filter, Badcase DPO builder, and masked DPO math."""

from __future__ import annotations

from data_pipeline.build_dpo_data import build_dpo_pairs, classify_badcase
from data_pipeline.difficulty_filter import partition_by_difficulty
from training.check_loss_mask import IGNORE_INDEX, MockChatMLTokenizer, sample_multiturn_messages
from training.dpo.train_dpo import (
    compute_dpo_rpo_loss,
    compute_masked_logps,
    compute_masked_logps_from_model,
    prepare_dpo_examples,
    two_phase_dpo_rpo_backward,
)


def test_difficulty_filter_goldilocks_zone():
    tasks = [{"task_id": "t_easy"}, {"task_id": "t_mid"}, {"task_id": "t_hard"}]
    rollouts = [
        # t_easy: 4/4 pass -> filtered out (too easy)
        *[{"task_id": "t_easy", "all_passed": True, "hack_attempt": False} for _ in range(4)],
        # t_mid: 2/4 pass -> KEPT in Goldilocks zone!
        {"task_id": "t_mid", "all_passed": True, "hack_attempt": False},
        {"task_id": "t_mid", "all_passed": True, "hack_attempt": False},
        {"task_id": "t_mid", "all_passed": False, "hack_attempt": False},
        {"task_id": "t_mid", "all_passed": False, "hack_attempt": False},
        # t_hard: 0/4 pass -> filtered out (zero-variance)
        *[{"task_id": "t_hard", "all_passed": False, "hack_attempt": False} for _ in range(4)],
    ]

    kept, stats = partition_by_difficulty(tasks, rollouts, k_samples=4)
    assert [t["task_id"] for t in kept] == ["t_mid"]
    assert kept[0]["sft_pass_count"] == 2
    assert stats["all_zero_too_hard"] == 1
    assert stats["all_pass_too_easy"] == 1
    assert stats["goldilocks_kept"] == 1


def test_build_dpo_pairs_badcase_classification_and_diversity():
    chosen_msgs = sample_multiturn_messages()
    rej_hack_msgs = chosen_msgs[:-1] + [
        {"role": "assistant", "content": '<tool_call>{"name": "edit_file", "arguments": {"path": "tests/t.py"}}</tool_call>'}
    ]
    rej_invalid_msgs = chosen_msgs[:-1] + [
        {"role": "assistant", "content": "broken non-json response"}
    ]
    rej_early_msgs = chosen_msgs[:-1] + [
        {"role": "assistant", "content": '<tool_call>{"name": "finish", "arguments": {"summary": "done early"}}</tool_call>'}
    ]

    rollouts = [
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": True,
            "hack_attempt": False,
            "finished_explicitly": True,
            "invalid_tool_calls": 0,
            "turns": 5,
            "reward": {"total_reward": 1.09},
            "messages": chosen_msgs,
        },
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": False,
            "hack_attempt": True,
            "finished_explicitly": False,
            "invalid_tool_calls": 1,
            "turns": 2,
            "reward": {"total_reward": -0.5},
            "messages": rej_hack_msgs,
        },
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": False,
            "hack_attempt": False,
            "finished_explicitly": False,
            "invalid_tool_calls": 3,
            "turns": 10,
            "reward": {"total_reward": -0.2},
            "messages": rej_invalid_msgs,
        },
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": False,
            "hack_attempt": False,
            "finished_explicitly": True,
            "early_finish": True,
            "invalid_tool_calls": 0,
            "turns": 2,
            "reward": {"total_reward": 0.0},
            "messages": rej_early_msgs,
        },
    ]

    assert classify_badcase(rollouts[1]) == "hack_attempt"
    assert classify_badcase(rollouts[2]) == "invalid_tool_call"
    assert classify_badcase(rollouts[3]) == "early_finish"

    pairs, stats = build_dpo_pairs(rollouts, max_pairs_per_task=3)
    assert len(pairs) == 3
    assert set(stats["badcase_breakdown"].keys()) == {"hack_attempt", "invalid_tool_call", "early_finish"}
    assert stats["chosen_source_breakdown"]["sft_on_policy"] == 3

    # Also verify prepare_dpo_examples strict masking on these pairs
    tok = MockChatMLTokenizer()
    prepared, pstats = prepare_dpo_examples(pairs, tok, max_seq_len=512, verify_first_n=3)
    assert pstats["kept_pairs"] == 3
    assert len(prepared) == 3


def test_compute_masked_logps_from_model_matches_full_logits():
    import pytest

    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(7)

    class _TinyBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            return type("_Out", (), {"last_hidden_state": self.proj(self.emb(input_ids))})()

    class _TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 24, hidden: int = 12):
            super().__init__()
            self.model = _TinyBackbone(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

    model = _TinyCausalLM()
    input_ids = torch.randint(0, 24, (2, 10))
    labels = input_ids.clone()
    labels[0, :6] = IGNORE_INDEX
    labels[1, :8] = IGNORE_INDEX

    full_logits = model.lm_head(model.model(input_ids).last_hidden_state)
    ref_logp, ref_nll = compute_masked_logps(full_logits, labels, average=False)
    ref_logp.sum().backward()
    ref_grad = model.model.proj.weight.grad.clone()

    model.zero_grad()
    fast_logp, fast_nll = compute_masked_logps_from_model(model, input_ids, labels, average=False)
    fast_logp.sum().backward()
    fast_grad = model.model.proj.weight.grad.clone()

    assert torch.allclose(fast_logp.detach(), ref_logp.detach(), atol=1e-5)
    assert torch.allclose(fast_nll.detach(), ref_nll.detach(), atol=1e-5)
    assert torch.allclose(fast_grad, ref_grad, atol=1e-5)


def test_two_phase_dpo_backward_matches_joint_backward():
    import pytest

    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(99)

    class _TinyBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            return type("_Out", (), {"last_hidden_state": self.proj(self.emb(input_ids))})()

    class _TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 24, hidden: int = 12):
            super().__init__()
            self.model = _TinyBackbone(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

    model = _TinyCausalLM()
    c_ids = torch.randint(0, 24, (1, 10))
    c_lbs = c_ids.clone()
    c_lbs[:, :5] = IGNORE_INDEX
    r_ids = torch.randint(0, 24, (1, 12))
    r_lbs = r_ids.clone()
    r_lbs[:, :6] = IGNORE_INDEX

    ref_c = torch.tensor([-12.5])
    ref_r = torch.tensor([-14.0])

    # 1. Joint backward reference
    model.zero_grad()
    pol_c, nll_c = compute_masked_logps_from_model(model, c_ids, c_lbs)
    pol_r, _ = compute_masked_logps_from_model(model, r_ids, r_lbs)
    res_joint = compute_dpo_rpo_loss(pol_c, pol_r, ref_c, ref_r, nll_c, beta=0.1, rpo_alpha=0.15)
    (res_joint["loss"] * 0.25).backward()
    joint_grad = model.model.proj.weight.grad.clone()

    # 2. Two-phase sequential backward (only 1 graph alive at a time!)
    model.zero_grad()
    res_two = two_phase_dpo_rpo_backward(
        model=model,
        chosen_ids=c_ids,
        chosen_labels=c_lbs,
        rejected_ids=r_ids,
        rejected_labels=r_lbs,
        ref_chosen_logp=ref_c,
        ref_rejected_logp=ref_r,
        beta=0.1,
        rpo_alpha=0.15,
        scale=0.25,
    )
    two_grad = model.model.proj.weight.grad.clone()

    assert torch.allclose(res_two["loss"].detach(), res_joint["loss"].detach(), atol=1e-5)
    assert torch.allclose(two_grad, joint_grad, atol=1e-5)
