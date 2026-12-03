"""Stage 1 Multi-turn Assistant-only Loss Mask SFT trainer for RL-CodeFix Agent.

Uses the verified ChatML loss-mask builder from ``training/check_loss_mask.py``
so that system, user, and tool observation turns always receive label = -100 while
only assistant reasoning, tool calls, and closing <|im_end|> tokens are supervised.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from training.check_loss_mask import (
    IGNORE_INDEX,
    build_qwen_chat_loss_mask,
    verify_assistant_only_mask,
)


def load_sft_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@dataclass
class PreparedSFTExample:
    task_id: str
    input_ids: List[int]
    labels: List[int]
    supervised_tokens: int


def prepare_sft_examples(
    rows: Sequence[Dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int = 8192,
    verify_first_n: int = 5,
    max_search_code_pipes: Optional[int] = None,
    mask_unverified_finish: bool = False,
) -> tuple[List[PreparedSFTExample], Dict[str, Any]]:
    """Tokenize multi-turn trajectories with strict Assistant-only Loss Masking."""
    examples: List[PreparedSFTExample] = []
    dropped_over_len = 0
    dropped_empty = 0
    masked_pipe_search_turns = 0
    masked_unverified_finish_turns = 0

    for idx, row in enumerate(rows):
        messages = row.get("messages") or []
        if not messages:
            dropped_empty += 1
            continue
        input_ids, labels, spans = build_qwen_chat_loss_mask(
            messages,
            tokenizer,
            max_search_code_pipes=max_search_code_pipes,
            mask_unverified_finish=mask_unverified_finish,
        )
        if idx < verify_first_n:
            verify_assistant_only_mask(input_ids, labels, spans, tokenizer)
        if len(input_ids) > max_seq_len:
            dropped_over_len += 1
            continue
        sup = sum(1 for lb in labels if lb != IGNORE_INDEX)
        if sup == 0:
            dropped_empty += 1
            continue
        for sp in spans:
            if sp.masked_reason == "pipe_regex_search":
                masked_pipe_search_turns += 1
            elif sp.masked_reason == "unverified_finish":
                masked_unverified_finish_turns += 1
        examples.append(
            PreparedSFTExample(
                task_id=str(row.get("task_id", f"row_{idx}")),
                input_ids=input_ids,
                labels=labels,
                supervised_tokens=sup,
            )
        )

    lengths = sorted(len(e.input_ids) for e in examples)
    total_tokens = sum(lengths)
    total_sup = sum(e.supervised_tokens for e in examples)

    def _pct(vals: List[int], p: float) -> int:
        if not vals:
            return 0
        pos = min(len(vals) - 1, int(math.floor(p * (len(vals) - 1))))
        return vals[pos]

    stats = {
        "input_rows": len(rows),
        "kept_examples": len(examples),
        "dropped_over_max_seq_len": dropped_over_len,
        "dropped_empty": dropped_empty,
        "max_seq_len": max_seq_len,
        "max_search_code_pipes": max_search_code_pipes,
        "mask_unverified_finish": mask_unverified_finish,
        "masked_pipe_search_turns": masked_pipe_search_turns,
        "masked_unverified_finish_turns": masked_unverified_finish_turns,
        "tok_len_p50": _pct(lengths, 0.50),
        "tok_len_p90": _pct(lengths, 0.90),
        "tok_len_max": lengths[-1] if lengths else 0,
        "total_tokens": total_tokens,
        "supervised_tokens": total_sup,
        "supervised_ratio": round(total_sup / max(1, total_tokens), 4),
    }
    return examples, stats


def collate_sft_batch(
    features: Sequence[Dict[str, List[int]]],
    pad_token_id: int,
    pad_to_multiple_of: int = 8,
) -> Dict[str, List[List[int]]]:
    """Pad variable-length multi-turn sequences cleanly (labels padded with -100)."""
    max_len = max(len(f["input_ids"]) for f in features)
    if pad_to_multiple_of > 1:
        rem = max_len % pad_to_multiple_of
        if rem != 0:
            max_len += pad_to_multiple_of - rem

    batch_input_ids: List[List[int]] = []
    batch_attention_mask: List[List[int]] = []
    batch_labels: List[List[int]] = []

    for f in features:
        ids = list(f["input_ids"])
        lbs = list(f["labels"])
        pad_n = max_len - len(ids)
        batch_input_ids.append(ids + [pad_token_id] * pad_n)
        batch_attention_mask.append([1] * len(ids) + [0] * pad_n)
        batch_labels.append(lbs + [IGNORE_INDEX] * pad_n)

    return {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attention_mask,
        "labels": batch_labels,
    }


def _extract_backbone_and_lm_head(model: Any) -> tuple[Any, Any]:
    """Unwrap DDP/PEFT wrappers to expose decoder backbone and lm_head cleanly."""
    m = model
    if hasattr(m, "module"):
        m = m.module
    if hasattr(m, "peft_config") and hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    return m.model, m.lm_head


def build_sparse_special_token_patch(
    model: Any,
    tokenizer: Any,
    token_strings: Sequence[str],
) -> Any:
    """Create a tiny trainable (K, H) embedding+lm_head override for collapsed special tokens.

    In Qwen2.5-Coder-3B-Instruct, ``<tool_call>`` (151657) and ``</tool_call>`` (151658)
    share identical untrained padding vectors with 284 unused vocab slots (cos_sim=1.0000).
    Standard LoRA freezes ``embed_tokens`` / ``lm_head``, making it algebraically impossible
    for the model to emit those tokens (P <= 1/284). This patch trains ONLY those K rows
    (16 KB) while keeping the remaining 151,934 vocab rows bit-for-bit frozen (zero alignment tax),
    then writes them cleanly back into the tied embedding matrix on ``merge_into_model()``.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    backbone, lm_head = _extract_backbone_and_lm_head(model)
    embed_weight = backbone.embed_tokens.weight
    lm_weight = lm_head.weight
    is_tied = bool(embed_weight.data_ptr() == lm_weight.data_ptr())

    token_ids: List[int] = []
    init_embed_rows: List[torch.Tensor] = []
    init_lm_rows: List[torch.Tensor] = []

    with torch.no_grad():
        embed_norm = float(embed_weight[:1000].float().norm(dim=-1).mean().item())
        lm_norm = float(lm_weight[:1000].float().norm(dim=-1).mean().item())
        for tok_str in token_strings:
            ids = tokenizer.encode(tok_str, add_special_tokens=False)
            if len(ids) != 1:
                continue
            tid = int(ids[0])
            if tid in token_ids:
                continue
            pieces = [tok_str[:2], tok_str[2:]] if tok_str.startswith("</") else [tok_str[:1], tok_str[1:]]
            sub_ids: List[int] = []
            for p in pieces:
                sub_ids.extend(tokenizer.encode(p, add_special_tokens=False))
            sub_ids = [sid for sid in sub_ids if sid != tid]
            if sub_ids:
                e_vec = embed_weight[sub_ids].float().mean(dim=0)
                e_vec = e_vec / e_vec.norm().clamp(min=1e-6) * embed_norm
                l_vec = lm_weight[sub_ids].float().mean(dim=0)
                l_vec = l_vec / l_vec.norm().clamp(min=1e-6) * lm_norm
            else:
                e_vec = embed_weight[tid].float().clone()
                l_vec = lm_weight[tid].float().clone()
            token_ids.append(tid)
            init_embed_rows.append(e_vec)
            init_lm_rows.append(l_vec)

    if not token_ids:
        return None

    class _SparseSpecialTokenPatch(nn.Module):
        def __init__(
            self,
            tids: List[int],
            init_embed: torch.Tensor,
            init_lm: torch.Tensor,
            tied: bool,
        ) -> None:
            super().__init__()
            self.token_ids = list(tids)
            self.tied = tied
            self.rows = nn.Parameter(init_embed.clone())
            self.lm_rows = None if tied else nn.Parameter(init_lm.clone())
            self._hook_handle: Any = None

        @property
        def output_rows(self) -> torch.Tensor:
            return self.rows if self.lm_rows is None else self.lm_rows

        def attach_embed_hook(self, embed_module: nn.Module) -> None:
            tids = self.token_ids

            def _hook(_mod: Any, args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
                inp_ids = args[0]
                patched = output
                cloned = False
                for idx_k, tid in enumerate(tids):
                    mask = inp_ids == tid
                    if mask.any():
                        if not cloned:
                            patched = patched.clone()
                            cloned = True
                        patched[mask] = self.rows[idx_k].to(dtype=patched.dtype, device=patched.device)
                return patched

            self._hook_handle = embed_module.register_forward_hook(_hook)

        def remove_hook(self) -> None:
            if self._hook_handle is not None:
                self._hook_handle.remove()
                self._hook_handle = None

        def apply_to_logits(self, active_hidden: torch.Tensor, active_logits: torch.Tensor) -> torch.Tensor:
            sp_logits = F.linear(active_hidden.float(), self.output_rows.float())  # (N_sup, K)
            idx_t = torch.tensor(self.token_ids, dtype=torch.long, device=active_logits.device)
            return active_logits.index_copy(1, idx_t, sp_logits)

        def merge_into_model(self, merged_model: Any) -> None:
            bb, head = _extract_backbone_and_lm_head(merged_model)
            out_r = self.output_rows
            with torch.no_grad():
                for idx_k, tid in enumerate(self.token_ids):
                    emb_val = self.rows[idx_k].detach().to(
                        dtype=bb.embed_tokens.weight.dtype,
                        device=bb.embed_tokens.weight.device,
                    )
                    bb.embed_tokens.weight[tid].copy_(emb_val)
                    if head.weight.data_ptr() != bb.embed_tokens.weight.data_ptr():
                        lm_val = out_r[idx_k].detach().to(
                            dtype=head.weight.dtype,
                            device=head.weight.device,
                        )
                        head.weight[tid].copy_(lm_val)

    init_e_mat = torch.stack(init_embed_rows, dim=0).to(dtype=torch.float32, device=embed_weight.device)
    init_l_mat = torch.stack(init_lm_rows, dim=0).to(dtype=torch.float32, device=lm_weight.device)
    patch = _SparseSpecialTokenPatch(token_ids, init_e_mat, init_l_mat, tied=is_tied)
    patch.attach_embed_hook(backbone.embed_tokens)
    return patch


def compute_masked_sft_loss(
    model: Any,
    input_ids: Any,
    labels: Any,
    attention_mask: Any = None,
    num_items_in_batch: Any = None,
    special_token_patch: Any = None,
) -> tuple[Any, Any]:
    """Compute Assistant-only causal LM cross-entropy by projecting lm_head ONLY on supervised tokens.

    In multi-turn coding trajectories, ~88% of tokens are masked (-100) observations.
    Standard CrossEntropyLoss materializes full (B, L, 152K) FP32 logits + grads (~9 GB at 8K).
    Projecting only supervised positions produces mathematically identical gradients
    while cutting LM-head peak VRAM by ~10x.
    """
    import torch.nn.functional as F

    backbone, lm_head = _extract_backbone_and_lm_head(model)
    # When batch has zero padding (e.g. bs=1), passing attention_mask=None keeps HuggingFace
    # Qwen2 on the O(L) Flash-SDPA is_causal=True fast path instead of allocating a 4D mask /
    # O(L^2) math-attention matrix (~4 GB at 8K on 7B!).
    eff_mask = attention_mask
    if eff_mask is not None and bool(eff_mask.all().item()):
        eff_mask = None
    out = backbone(input_ids=input_ids, attention_mask=eff_mask, use_cache=False)
    hidden = out.last_hidden_state  # (B, L, H)

    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    sup_mask = shift_labels != IGNORE_INDEX

    if sup_mask.any():
        active_hidden = shift_hidden[sup_mask]  # (N_sup, H)
        active_labels = shift_labels[sup_mask]  # (N_sup,)
        active_logits = lm_head(active_hidden.to(lm_head.weight.dtype)).float()  # (N_sup, V) — ~10x smaller!
        if special_token_patch is not None:
            active_logits = special_token_patch.apply_to_logits(active_hidden, active_logits)
        if num_items_in_batch is not None:
            loss = F.cross_entropy(active_logits, active_labels, reduction="sum") / num_items_in_batch
        else:
            loss = F.cross_entropy(active_logits, active_labels, reduction="mean")
    else:
        loss = hidden.sum() * 0.0

    return loss, out


def _run_training(cfg: Dict[str, Any], dry_run: bool = False) -> None:
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    model_path = cfg["model_name_or_path"]
    train_file = cfg["train_file"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = load_sft_jsonl(train_file)
    raw_pipe_cap = cfg.get("max_search_code_pipes", None)
    examples, stats = prepare_sft_examples(
        rows=raw_rows,
        tokenizer=tokenizer,
        max_seq_len=int(cfg.get("max_seq_len", 8192)),
        verify_first_n=5,
        max_search_code_pipes=None if raw_pipe_cap is None else int(raw_pipe_cap),
        mask_unverified_finish=bool(cfg.get("mask_unverified_finish", False)),
    )
    print("=== Stage 1 Multi-turn SFT Dataset Stats ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    (output_dir / "sft_dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not examples:
        raise RuntimeError(f"No valid training examples left after filtering {train_file}!")

    class _TorchSFTDataset(Dataset):
        def __init__(self, items: List[PreparedSFTExample]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Dict[str, List[int]]:
            it = self.items[idx]
            return {"input_ids": it.input_ids, "labels": it.labels}

    class _TorchCollator:
        def __init__(self, pad_id: int) -> None:
            self.pad_id = pad_id

        def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
            # Avoid trailing pad zeros when batch_size == 1 so Qwen2 stays on O(L) Flash-SDPA!
            mult = 1 if len(features) == 1 else 8
            padded = collate_sft_batch(features, pad_token_id=self.pad_id, pad_to_multiple_of=mult)
            return {k: torch.tensor(v, dtype=torch.long) for k, v in padded.items()}

    train_ds = _TorchSFTDataset(examples)
    collator = _TorchCollator(pad_id=int(tokenizer.pad_token_id))
    sample_batch = collator([train_ds[0]])
    print(
        f"[CHECK] Sample batch shape={tuple(sample_batch['input_ids'].shape)}, "
        f"supervised={(sample_batch['labels'] != IGNORE_INDEX).sum().item()}"
    )

    if dry_run:
        print("[DRY-RUN PASS] Tokenization, loss mask assertions, and collator succeeded.")
        return

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": cfg.get("attn_implementation", "sdpa"),
        "trust_remote_code": True,
    }
    if cfg.get("qlora", False):
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    model.config.use_cache = False

    if cfg.get("use_lora", True):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if cfg.get("qlora", False):
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
            # Keep frozen embed_tokens & lm_head in bf16 (saves ~2.2 GB on untied 7B vs fp32 cast!)
            for mod_attr in ("embed_tokens", "lm_head"):
                sub = getattr(model.model, mod_attr, None) if mod_attr == "embed_tokens" else getattr(model, mod_attr, None)
                if sub is not None and hasattr(sub, "weight") and not sub.weight.requires_grad:
                    sub.to(torch.bfloat16)

        lora_cfg = LoraConfig(
            r=int(cfg.get("lora_r", 32)),
            lora_alpha=int(cfg.get("lora_alpha", 64)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            target_modules=cfg.get("lora_target_modules", "all-linear"),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        if cfg.get("gradient_checkpointing", True) and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.print_trainable_parameters()

    special_token_patch = None
    trainable_special_tokens = cfg.get("trainable_special_tokens") or []
    if trainable_special_tokens:
        special_token_patch = build_sparse_special_token_patch(
            model=model,
            tokenizer=tokenizer,
            token_strings=trainable_special_tokens,
        )
        if special_token_patch is not None:
            model._codefix_special_token_patch = special_token_patch
            n_sp_params = sum(p.numel() for p in special_token_patch.parameters())
            print(
                f"[SPECIAL-TOKEN PATCH] Enabled sparse trainable rows for token_ids={special_token_patch.token_ids} "
                f"({trainable_special_tokens}), tied={special_token_patch.tied}, params={n_sp_params} "
                f"(remaining vocab rows strictly frozen)."
            )

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(cfg.get("num_train_epochs", 3.0)),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 16)),
        learning_rate=float(cfg.get("learning_rate", 5e-5)),
        lr_scheduler_type=str(cfg.get("lr_scheduler_type", "cosine")),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        bf16=True,
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=str(cfg.get("optim", "adamw_torch")),
        logging_steps=int(cfg.get("logging_steps", 5)),
        save_strategy="epoch",
        save_total_limit=2,
        report_to=str(cfg.get("report_to", "none")),
        run_name=str(cfg.get("run_name", "rl_codefix_sft")),
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )

    special_token_lr = float(cfg.get("special_token_lr", 1e-3))

    class _MaskedLMHeadTrainer(Trainer):
        """Trainer subclass using masked-position LM-head projection with exact HF accumulation scaling."""

        def create_optimizer(self):
            if self.optimizer is not None:
                return self.optimizer
            if special_token_patch is None:
                return super().create_optimizer()

            special_param_ids = {id(p) for p in special_token_patch.parameters()}
            decay_params = []
            no_decay_params = []
            special_params = []
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if id(param) in special_param_ids:
                    special_params.append(param)
                elif any(nd in name for nd in ("bias", "layernorm", "layer_norm", "rmsnorm", "norm")):
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)

            groups = [
                {"params": decay_params, "weight_decay": self.args.weight_decay, "lr": self.args.learning_rate},
                {"params": no_decay_params, "weight_decay": 0.0, "lr": self.args.learning_rate},
                {"params": special_params, "weight_decay": 0.0, "lr": special_token_lr},
            ]
            active_groups = [g for g in groups if g["params"]]
            if str(self.args.optim) == "paged_adamw_8bit":
                import bitsandbytes as bnb

                self.optimizer = bnb.optim.PagedAdamW8bit(
                    active_groups,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
            else:
                self.optimizer = torch.optim.AdamW(
                    active_groups,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                )
            return self.optimizer

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            use_token_denom = (
                getattr(self, "model_accepts_loss_kwargs", False)
                and num_items_in_batch is not None
            )
            loss, out = compute_masked_sft_loss(
                model=model,
                input_ids=inputs["input_ids"],
                labels=inputs["labels"],
                attention_mask=inputs.get("attention_mask"),
                num_items_in_batch=num_items_in_batch if use_token_denom else None,
                special_token_patch=special_token_patch,
            )
            if use_token_denom and getattr(self.args, "average_tokens_across_devices", False):
                loss = loss * (self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu)
            return (loss, out) if return_outputs else loss

    trainer = _MaskedLMHeadTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()

    if special_token_patch is not None:
        special_token_patch.remove_hook()
        if hasattr(model, "_codefix_special_token_patch"):
            delattr(model, "_codefix_special_token_patch")

    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    if special_token_patch is not None:
        torch.save(
            {
                "token_ids": special_token_patch.token_ids,
                "tied": special_token_patch.tied,
                "rows": special_token_patch.rows.detach().cpu(),
                "lm_rows": (
                    None
                    if special_token_patch.lm_rows is None
                    else special_token_patch.lm_rows.detach().cpu()
                ),
            },
            str(adapter_dir / "special_token_rows.pt"),
        )
    print(f"[SAVED] Final checkpoint -> {adapter_dir}")

    if cfg.get("use_lora", True) and cfg.get("save_merged", True):
        merged_dir = output_dir / "final_merged"
        if cfg.get("qlora", False):
            # Lossless QLoRA merge: free 4-bit GPU model, reload unquantized BF16 base on CPU RAM,
            # merge trained LoRA + sparse special-token rows into BF16, and save standalone HF weights.
            import gc
            from peft import PeftModel

            print("[MERGE] QLoRA lossless offline merge: freeing 4-bit GPU model & merging into BF16 base on CPU...", flush=True)
            del trainer, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            cpu_base = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=torch.bfloat16,
                device_map="cpu",
                trust_remote_code=True,
            )
            cpu_peft = PeftModel.from_pretrained(cpu_base, str(adapter_dir))
            merged = cpu_peft.merge_and_unload()
        else:
            merged = model.merge_and_unload()

        if special_token_patch is not None:
            special_token_patch.merge_into_model(merged)
            # Post-merge sanity check: verify special token probabilities on train[0] (skip on CPU for 7B speed if huge)
            import torch.nn.functional as F

            merged.eval()
            device = next(merged.parameters()).device
            if device.type == "cuda":
                ex0 = examples[0]
                x0 = torch.tensor([ex0.input_ids], dtype=torch.long, device=device)
                y0 = torch.tensor([ex0.labels], dtype=torch.long, device=device)
                with torch.no_grad():
                    bb, head = _extract_backbone_and_lm_head(merged)
                    h0 = bb(input_ids=x0, use_cache=False).last_hidden_state[:, :-1, :]
                    sy0 = y0[:, 1:]
                    sm0 = sy0 != IGNORE_INDEX
                    logits0 = head(h0[sm0]).float()
                    probs0 = F.softmax(logits0, dim=-1)
                    t0 = sy0[sm0]
                    for tid in special_token_patch.token_ids:
                        pos = (t0 == tid).nonzero(as_tuple=True)[0]
                        if len(pos) > 0:
                            mean_p = float(probs0[pos, tid].mean().item())
                            print(f"[POST-MERGE CHECK] token_id={tid} ({tokenizer.decode([tid])}) mean_prob={mean_p:.4f}")
            else:
                bb, head = _extract_backbone_and_lm_head(merged)
                for idx_k, tid in enumerate(special_token_patch.token_ids):
                    em_norm = float(bb.embed_tokens.weight[tid].float().norm().item())
                    lm_norm = float(head.weight[tid].float().norm().item())
                    print(
                        f"[POST-MERGE CHECK (CPU BF16)] token_id={tid} ({tokenizer.decode([tid])}) "
                        f"embed_norm={em_norm:.4f} lm_head_norm={lm_norm:.4f}"
                    )
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"[SAVED] Merged standalone HF weights (ready for vLLM & Stage 2/3) -> {merged_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Multi-turn Assistant-only SFT Trainer.")
    parser.add_argument("--config", required=True, help="Path to YAML training config.")
    parser.add_argument("--train-file", default="", help="Optional override for train_file.")
    parser.add_argument("--output-dir", default="", help="Optional override for output_dir.")
    parser.add_argument("--dry-run", action="store_true", help="Validate tokenization & loss mask on CPU only.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.train_file:
        cfg["train_file"] = args.train_file
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    _run_training(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
