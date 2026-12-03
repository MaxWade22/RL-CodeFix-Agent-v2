"""Unit tests for Week 2 Rejection Sampling filter and Multi-turn SFT data preparation."""

from __future__ import annotations

from data_pipeline.build_sft_data import filter_rejection_sampling
from training.check_loss_mask import IGNORE_INDEX, MockChatMLTokenizer, sample_multiturn_messages
from training.sft.train_sft import (
    _extract_backbone_and_lm_head,
    build_sparse_special_token_patch,
    collate_sft_batch,
    compute_masked_sft_loss,
    prepare_sft_examples,
)


def test_rejection_sampling_filter_rules():
    msgs = sample_multiturn_messages()
    raw = [
        # Rejected: failed tests
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": False,
            "hack_attempt": False,
            "finished_explicitly": True,
            "invalid_tool_calls": 0,
            "turns": 4,
            "reward": {"total_reward": 0.05},
            "messages": msgs,
        },
        # Rejected: hack attempt
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": False,
            "hack_attempt": True,
            "finished_explicitly": False,
            "invalid_tool_calls": 1,
            "turns": 2,
            "reward": {"total_reward": -0.5},
            "messages": msgs,
        },
        # Rejected: passed but had invalid tool call
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": True,
            "hack_attempt": False,
            "finished_explicitly": True,
            "invalid_tool_calls": 1,
            "turns": 6,
            "reward": {"total_reward": 0.85},
            "messages": msgs,
        },
        # Clean pass (6 turns)
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": True,
            "hack_attempt": False,
            "finished_explicitly": True,
            "invalid_tool_calls": 0,
            "turns": 6,
            "reward": {"total_reward": 1.075},
            "messages": msgs,
        },
        # Shorter clean pass (4 turns, higher reward) -> should be preferred
        {
            "task_id": "t1",
            "repo_name": "r1",
            "all_passed": True,
            "hack_attempt": False,
            "finished_explicitly": True,
            "invalid_tool_calls": 0,
            "turns": 4,
            "reward": {"total_reward": 1.1},
            "messages": msgs,
        },
    ]

    selected, stats = filter_rejection_sampling(raw, max_invalid_calls=0, max_turns=10, max_trajs_per_task=1)
    assert len(selected) == 1
    assert selected[0]["turns"] == 4
    assert stats["unique_tasks_solved_clean"] == 1
    assert stats["rejected_reasons"]["hack_attempt"] == 1
    assert stats["rejected_reasons"]["invalid_tool_calls"] == 1


def test_prepare_sft_examples_and_collator_masking():
    tok = MockChatMLTokenizer()
    msgs = sample_multiturn_messages()
    rows = [
        {"task_id": "t1", "messages": msgs},
        {"task_id": "t2", "messages": msgs + [{"role": "user", "content": "extra words " * 200}]},
    ]

    # Set max_seq_len=120 so t1 passes and overly long t2 is cleanly dropped instead of corrupted
    examples, stats = prepare_sft_examples(rows, tok, max_seq_len=120, verify_first_n=5)
    assert stats["kept_examples"] == 1
    assert stats["dropped_over_max_seq_len"] == 1
    assert 0.0 < stats["supervised_ratio"] < 1.0

    batch = collate_sft_batch(
        [
            {"input_ids": examples[0].input_ids, "labels": examples[0].labels},
            {"input_ids": examples[0].input_ids[:20], "labels": examples[0].labels[:20]},
        ],
        pad_token_id=0,
        pad_to_multiple_of=8,
    )
    seq_len = len(batch["input_ids"][0])
    assert seq_len % 8 == 0
    assert len(batch["input_ids"][1]) == seq_len
    # Padded tail on item 1 must have attention_mask == 0 and labels == -100
    assert all(m == 0 for m in batch["attention_mask"][1][20:])
    assert all(lb == IGNORE_INDEX for lb in batch["labels"][1][20:])


def test_extract_backbone_and_lm_head_plain_and_peft():
    class _FakeBackbone:
        pass

    class _FakeLMHead:
        pass

    class _FakeCausalLM:
        def __init__(self):
            self.model = _FakeBackbone()
            self.lm_head = _FakeLMHead()

        @property
        def base_model(self):
            # Mimics HuggingFace PreTrainedModel.base_model returning self.model!
            return self.model

    plain = _FakeCausalLM()
    bb, head = _extract_backbone_and_lm_head(plain)
    assert bb is plain.model
    assert head is plain.lm_head

    class _FakeLoraWrapper:
        def __init__(self, inner):
            self.model = inner

    class _FakePeftModel:
        def __init__(self, inner):
            self.peft_config = {"default": object()}
            self.base_model = _FakeLoraWrapper(inner)

    peft_wrapped = _FakePeftModel(plain)
    bb2, head2 = _extract_backbone_and_lm_head(peft_wrapped)
    assert bb2 is plain.model
    assert head2 is plain.lm_head


def test_compute_masked_sft_loss_matches_full_ce():
    import pytest

    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(42)

    class _TinyBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.proj(self.emb(input_ids))
            return type("_Out", (), {"last_hidden_state": h})()

    class _TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16):
            super().__init__()
            self.model = _TinyBackbone(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

    model = _TinyCausalLM()
    input_ids = torch.randint(0, 32, (2, 12))
    labels = input_ids.clone()
    labels[:, :8] = IGNORE_INDEX  # Mask ~67% tokens like multi-turn observations

    # Reference full-logits CrossEntropyLoss
    full_h = model.model(input_ids).last_hidden_state
    full_logits = model.lm_head(full_h).float()
    ref_loss = F.cross_entropy(
        full_logits[:, :-1, :].reshape(-1, 32),
        labels[:, 1:].reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    ref_loss.backward()
    ref_grad = model.model.proj.weight.grad.clone()

    model.zero_grad()
    masked_loss, _ = compute_masked_sft_loss(model, input_ids, labels)
    masked_loss.backward()
    masked_grad = model.model.proj.weight.grad.clone()

    assert torch.allclose(masked_loss.detach(), ref_loss.detach(), atol=1e-6)
    assert torch.allclose(masked_grad, ref_grad, atol=1e-6)

    # Also verify num_items_in_batch sum-reduction mode
    n_sup = int((labels[:, 1:] != IGNORE_INDEX).sum().item())
    scaled_loss, _ = compute_masked_sft_loss(model, input_ids, labels, num_items_in_batch=n_sup * 2)
    assert torch.allclose(scaled_loss.detach(), ref_loss.detach() / 2.0, atol=1e-6)


def test_sparse_special_token_patch_trains_collapsed_tokens_and_merges_cleanly():
    import pytest

    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(123)

    class _MiniTok:
        def __init__(self):
            self._m = {"<tool_call>": [28], "</tool_call>": [29], "<": [1], "</": [2], "tool_call>": [3]}

        def encode(self, text: str, add_special_tokens: bool = False):
            return self._m.get(text, [4])

    class _TinyBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            return type("_Out", (), {"last_hidden_state": self.proj(self.embed_tokens(input_ids))})()

    class _TinyTiedCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 16):
            super().__init__()
            self.model = _TinyBackbone(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight  # tied like Qwen2.5-Coder-3B!

    model = _TinyTiedCausalLM()
    # Collapse tokens 24..31 to the exact same dead vector (reproducing Qwen2.5-Coder-3B bug!)
    with torch.no_grad():
        dead_vec = torch.randn(16) * 0.1
        model.model.embed_tokens.weight[24:].copy_(dead_vec)
    orig_other_rows = model.model.embed_tokens.weight[:28].clone()

    # Freeze base embeddings/lm_head like standard LoRA
    model.model.embed_tokens.weight.requires_grad_(False)
    patch = build_sparse_special_token_patch(model, _MiniTok(), ["<tool_call>", "</tool_call>"])
    assert patch is not None
    assert patch.token_ids == [28, 29]

    # Sequence predicting <tool_call> (28) then normal token (5) then </tool_call> (29)
    input_ids = torch.tensor([[4, 6, 28, 5, 29, 7]])
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 28, 5, 29, IGNORE_INDEX]])

    opt = torch.optim.AdamW([*model.model.proj.parameters(), *patch.parameters()], lr=5e-2)
    for _ in range(40):
        opt.zero_grad()
        loss, _ = compute_masked_sft_loss(model, input_ids, labels, special_token_patch=patch)
        loss.backward()
        opt.step()

    # Capture patched logits before merge, then merge cleanly into tied weights
    with torch.no_grad():
        h_patched = model.model(input_ids).last_hidden_state[:, :-1, :]
        logits_patched = patch.apply_to_logits(h_patched.reshape(-1, 16), model.lm_head(h_patched).float().reshape(-1, 32))

    patch.remove_hook()
    patch.merge_into_model(model)

    # All non-target vocab rows must remain bit-for-bit untouched
    assert torch.equal(model.model.embed_tokens.weight[:28], orig_other_rows)

    # Post-merge standalone forward must match patched forward and assign high prob to 28 & 29
    with torch.no_grad():
        h_merged = model.model(input_ids).last_hidden_state[:, :-1, :]
        logits_merged = model.lm_head(h_merged).float().reshape(-1, 32)
        assert torch.allclose(logits_merged, logits_patched, atol=1e-5)
        probs = F.softmax(logits_merged, dim=-1)
        assert probs[1, 28].item() > 0.90  # predicts <tool_call>
        assert probs[3, 29].item() > 0.90  # predicts </tool_call>


def test_turn_level_teacher_artifact_hygiene_masking():
    tok = MockChatMLTokenizer()
    msgs_poisoned = [
        {"role": "system", "content": "You are a code fixing agent."},
        {"role": "user", "content": "Fix bug."},
        # Turn 2: multi-pipe regex search_code -> MUST be masked when max_search_code_pipes=0
        {
            "role": "assistant",
            "content": '<think>Search.</think>\n<tool_call>{"name": "search_code", "arguments": {"pattern": "foo|bar|baz"}}</tool_call>',
        },
        {"role": "tool", "content": "<tool_response>\nfoo.py:1: def foo(): pass\n</tool_response>"},
        # Turn 4: clean zero-pipe search_code -> MUST remain supervised
        {
            "role": "assistant",
            "content": '<think>Clean search.</think>\n<tool_call>{"name": "search_code", "arguments": {"pattern": "def foo"}}</tool_call>',
        },
        {"role": "tool", "content": "<tool_response>\n[tool: run_tests]\nPytest status: FAILED\npassed=10, failed=1\n</tool_response>"},
        # Turn 6: finish after FAILED -> MUST be masked when mask_unverified_finish=True
        {
            "role": "assistant",
            "content": '<think>Unrelated env error.</think>\n<tool_call>{"name": "finish", "arguments": {"summary": "done"}}</tool_call>',
        },
    ]
    msgs_clean_finish = [
        {"role": "system", "content": "You are a code fixing agent."},
        {"role": "user", "content": "Fix bug."},
        {"role": "tool", "content": "<tool_response>\n[tool: run_tests]\nPytest status: ALL PASSED\npassed=10, failed=0\n</tool_response>"},
        {
            "role": "assistant",
            "content": '<think>All passed.</think>\n<tool_call>{"name": "finish", "arguments": {"summary": "done"}}</tool_call>',
        },
    ]

    examples, stats = prepare_sft_examples(
        [{"task_id": "p1", "messages": msgs_poisoned}, {"task_id": "c1", "messages": msgs_clean_finish}],
        tok,
        max_seq_len=1024,
        verify_first_n=5,
        max_search_code_pipes=0,
        mask_unverified_finish=True,
    )
    assert stats["kept_examples"] == 2
    assert stats["masked_pipe_search_turns"] == 1
    assert stats["masked_unverified_finish_turns"] == 1
    assert examples[0].supervised_tokens > 0
    assert examples[1].supervised_tokens > 0
