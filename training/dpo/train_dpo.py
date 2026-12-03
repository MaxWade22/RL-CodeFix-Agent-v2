"""Stage 2 Multi-turn Observation-Masked DPO (+ RPO-alpha) Trainer.

Key design points beyond stock single-turn DPOTrainer:
1. Strict multi-turn Assistant-only log-probability masking via ``build_qwen_chat_loss_mask``:
   tool observation tokens (~85-88% of sequence) are masked to -100 so environment
   output length never distorts DPO implicit rewards.
2. Zero extra Reference-Model VRAM overhead: computes frozen reference log-probs via
   PEFT ``with model.disable_adapter():`` sharing the Stage-1 merged base weights.
3. RPO-alpha SFT NLL regularization on Chosen assistant tokens to prevent Chosen
   log-prob collapse (classic offline DPO degradation pitfall).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

from training.check_loss_mask import (
    IGNORE_INDEX,
    build_qwen_chat_loss_mask,
    verify_assistant_only_mask,
)


def load_dpo_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@dataclass
class PreparedDPOPair:
    task_id: str
    badcase_type: str
    chosen_input_ids: List[int]
    chosen_labels: List[int]
    rejected_input_ids: List[int]
    rejected_labels: List[int]


def prepare_dpo_examples(
    rows: Sequence[Dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int = 8192,
    verify_first_n: int = 5,
) -> Tuple[List[PreparedDPOPair], Dict[str, Any]]:
    """Tokenize multi-turn Chosen/Rejected pairs with strict Assistant-only masks."""
    examples: List[PreparedDPOPair] = []
    dropped_over_len = 0
    dropped_invalid = 0

    for idx, row in enumerate(rows):
        c_msgs = row.get("chosen_messages") or []
        r_msgs = row.get("rejected_messages") or []
        if not c_msgs or not r_msgs:
            dropped_invalid += 1
            continue

        c_ids, c_lbs, c_spans = build_qwen_chat_loss_mask(c_msgs, tokenizer)
        r_ids, r_lbs, r_spans = build_qwen_chat_loss_mask(r_msgs, tokenizer)

        if idx < verify_first_n:
            verify_assistant_only_mask(c_ids, c_lbs, c_spans, tokenizer)
            verify_assistant_only_mask(r_ids, r_lbs, r_spans, tokenizer)

        if len(c_ids) > max_seq_len or len(r_ids) > max_seq_len:
            dropped_over_len += 1
            continue

        c_sup = sum(1 for lb in c_lbs if lb != IGNORE_INDEX)
        r_sup = sum(1 for lb in r_lbs if lb != IGNORE_INDEX)
        if c_sup == 0 or r_sup == 0:
            dropped_invalid += 1
            continue

        examples.append(
            PreparedDPOPair(
                task_id=str(row.get("task_id", f"pair_{idx}")),
                badcase_type=str(row.get("badcase_type", "unknown")),
                chosen_input_ids=c_ids,
                chosen_labels=c_lbs,
                rejected_input_ids=r_ids,
                rejected_labels=r_lbs,
            )
        )

    c_lens = sorted(len(e.chosen_input_ids) for e in examples)
    r_lens = sorted(len(e.rejected_input_ids) for e in examples)
    stats = {
        "input_pairs": len(rows),
        "kept_pairs": len(examples),
        "dropped_over_max_seq_len": dropped_over_len,
        "dropped_invalid": dropped_invalid,
        "max_seq_len": max_seq_len,
        "chosen_len_max": c_lens[-1] if c_lens else 0,
        "rejected_len_max": r_lens[-1] if r_lens else 0,
    }
    return examples, stats


def _extract_backbone_and_lm_head(model: Any) -> Tuple[Any, Any]:
    """Unwrap DDP/PEFT wrappers to expose decoder backbone and lm_head cleanly."""
    m = model
    if hasattr(m, "module"):
        m = m.module
    if hasattr(m, "peft_config") and hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    return m.model, m.lm_head


def compute_masked_logps_from_model(
    model: Any,
    input_ids: Any,
    labels: Any,
    attention_mask: Any = None,
    average: bool = False,
) -> Tuple[Any, Any]:
    """Compute assistant-only log-probs by projecting lm_head ONLY on supervised tokens.

    Eliminates full (B, L, 152K) logits allocation (~9 GB at 8K context) with exact gradients.
    """
    import torch
    import torch.nn.functional as F

    backbone, lm_head = _extract_backbone_and_lm_head(model)

    hidden = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    ).last_hidden_state
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    sup_mask = shift_labels != IGNORE_INDEX

    batch_size = input_ids.shape[0]
    seq_logps = []
    mean_nlls = []
    for b in range(batch_size):
        b_mask = sup_mask[b]
        if not b_mask.any():
            zero = hidden.sum() * 0.0
            seq_logps.append(zero)
            mean_nlls.append(zero)
            continue
        active_h = shift_hidden[b][b_mask]
        active_y = shift_labels[b][b_mask]
        active_logits = lm_head(active_h.to(lm_head.weight.dtype)).float()
        log_probs = F.log_softmax(active_logits, dim=-1)
        tok_logps = torch.gather(log_probs, dim=-1, index=active_y.unsqueeze(-1)).squeeze(-1)
        s_logp = tok_logps.sum()
        n_tok = tok_logps.numel()
        mean_nlls.append(-s_logp / n_tok)
        seq_logps.append((s_logp / n_tok) if average else s_logp)

    return torch.stack(seq_logps), torch.stack(mean_nlls)


def compute_masked_logps(logits: Any, labels: Any, average: bool = False) -> Tuple[Any, Any]:
    """Compute per-sequence assistant-only log-prob sum (or mean) and mean NLL.

    Args:
        logits: Tensor of shape ``(B, L, V)``
        labels: Tensor of shape ``(B, L)`` with ``-100`` on non-assistant tokens.
    Returns:
        ``(seq_logp, mean_nll)`` each of shape ``(B,)``.
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != IGNORE_INDEX
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    masked_logps = token_logps * mask

    token_counts = mask.sum(dim=-1).clamp(min=1)
    sum_logps = masked_logps.sum(dim=-1)
    mean_nll = -sum_logps / token_counts
    seq_logp = (sum_logps / token_counts) if average else sum_logps
    return seq_logp, mean_nll


def compute_dpo_rpo_loss(
    policy_chosen_logp: Any,
    policy_rejected_logp: Any,
    ref_chosen_logp: Any,
    ref_rejected_logp: Any,
    chosen_nll: Any,
    beta: float = 0.1,
    rpo_alpha: float = 0.1,
) -> Dict[str, Any]:
    """Compute DPO loss + optional RPO-alpha NLL stabilizer and reward margin metrics."""
    import torch.nn.functional as F

    chosen_rewards = beta * (policy_chosen_logp - ref_chosen_logp)
    rejected_rewards = beta * (policy_rejected_logp - ref_rejected_logp)
    margins = chosen_rewards - rejected_rewards

    dpo_loss = -F.logsigmoid(margins).mean()
    nll_loss = chosen_nll.mean()
    total_loss = dpo_loss + (rpo_alpha * nll_loss)
    accuracy = (margins > 0).float().mean()

    return {
        "loss": total_loss,
        "dpo_loss": dpo_loss.detach(),
        "nll_loss": nll_loss.detach(),
        "rewards_chosen": chosen_rewards.detach().mean(),
        "rewards_rejected": rejected_rewards.detach().mean(),
        "rewards_margin": margins.detach().mean(),
        "rewards_accuracy": accuracy.detach(),
    }


def two_phase_dpo_rpo_backward(
    model: Any,
    chosen_ids: Any,
    chosen_labels: Any,
    rejected_ids: Any,
    rejected_labels: Any,
    ref_chosen_logp: Any,
    ref_rejected_logp: Any,
    beta: float = 0.1,
    rpo_alpha: float = 0.1,
    scale: float = 1.0,
    average: bool = False,
    autocast_ctx: Any = None,
) -> Dict[str, Any]:
    """Exact two-phase DPO+RPO backward holding ONLY ONE 8K activation graph in VRAM at a time.

    Uses the scalar chain rule on ``(pol_c_logp, pol_r_logp, chosen_nll)`` so Chosen and Rejected
    backward passes execute sequentially, cutting peak activation VRAM in half with exact gradients
    (requires deterministic forward, e.g. ``lora_dropout == 0.0``).
    """
    import torch

    ctx = autocast_ctx or contextlib.nullcontext

    # 0. Exact scalar values & chain-rule derivatives under no_grad (0 activation graph memory)
    with torch.no_grad(), ctx():
        pol_c_det, nll_c_det = compute_masked_logps_from_model(model, chosen_ids, chosen_labels, average=average)
        pol_r_det, _ = compute_masked_logps_from_model(model, rejected_ids, rejected_labels, average=average)

    res = compute_dpo_rpo_loss(
        policy_chosen_logp=pol_c_det,
        policy_rejected_logp=pol_r_det,
        ref_chosen_logp=ref_chosen_logp,
        ref_rejected_logp=ref_rejected_logp,
        chosen_nll=nll_c_det,
        beta=beta,
        rpo_alpha=rpo_alpha,
    )
    margins = beta * ((pol_c_det - ref_chosen_logp) - (pol_r_det - ref_rejected_logp))
    sig_neg = torch.sigmoid(-margins)
    w_c = (-beta * sig_neg * scale).detach()
    w_r = (beta * sig_neg * scale).detach()
    w_nll = float(rpo_alpha * scale)

    # 1. Chosen backward (graph freed immediately on return)
    with ctx():
        pol_c, nll_c = compute_masked_logps_from_model(model, chosen_ids, chosen_labels, average=average)
    ((w_c * pol_c) + (w_nll * nll_c)).mean().backward()
    del pol_c, nll_c

    # 2. Rejected backward (Chosen graph already freed!)
    with ctx():
        pol_r, _ = compute_masked_logps_from_model(model, rejected_ids, rejected_labels, average=average)
    (w_r * pol_r).mean().backward()
    del pol_r

    return res


def _run_dpo_training(cfg: Dict[str, Any], dry_run: bool = False) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    model_path = cfg["model_name_or_path"]
    train_file = cfg["train_file"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = load_dpo_jsonl(train_file)
    examples, stats = prepare_dpo_examples(
        rows=raw_rows,
        tokenizer=tokenizer,
        max_seq_len=int(cfg.get("max_seq_len", 8192)),
        verify_first_n=5,
    )
    print("=== Stage 2 Multi-turn Observation-Masked DPO Dataset Stats ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    (output_dir / "dpo_dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not examples:
        raise RuntimeError(f"No valid DPO pairs left after filtering {train_file}!")

    if dry_run:
        print("[DRY-RUN PASS] Multi-turn DPO tokenization and assistant-only loss mask verified.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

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
        lora_dropout=float(cfg.get("lora_dropout", 0.0)),
        target_modules=cfg.get("lora_target_modules", "all-linear"),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if cfg.get("gradient_checkpointing", True) and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if not cfg.get("qlora", False):
        model.to(device)
    model.print_trainable_parameters()

    beta = float(cfg.get("beta", 0.1))
    rpo_alpha = float(cfg.get("rpo_alpha", 0.1))
    avg_logp = bool(cfg.get("length_normalize_logp", False))
    two_phase = bool(cfg.get("two_phase_backward", cfg.get("qlora", False)))
    epochs = int(cfg.get("num_train_epochs", 2))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 16))
    lr = float(cfg.get("learning_rate", 5e-6))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))

    total_opt_steps = max(1, math.ceil((len(examples) * epochs) / grad_accum))
    warmup_steps = max(1, int(total_opt_steps * float(cfg.get("warmup_ratio", 0.05))))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if str(cfg.get("optim", "adamw_torch")) == "paged_adamw_8bit":
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(
            trainable_params,
            lr=lr,
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=lr,
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    print(f"[DPO CONFIG] qlora={bool(cfg.get('qlora', False))} two_phase_backward={two_phase} optim={cfg.get('optim', 'adamw_torch')}", flush=True)

    history: List[Dict[str, float]] = []
    global_step = 0
    model.train()
    optimizer.zero_grad()

    autocast_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if device.type == "cuda"
        else contextlib.nullcontext
    )
    seed = int(cfg.get("seed", 42))

    for epoch in range(1, epochs + 1):
        epoch_examples = list(examples)
        random.Random(seed + epoch).shuffle(epoch_examples)
        accum_metrics: Dict[str, List[float]] = {
            "loss": [],
            "dpo_loss": [],
            "nll_loss": [],
            "rewards_chosen": [],
            "rewards_rejected": [],
            "rewards_margin": [],
            "rewards_accuracy": [],
        }

        for idx, ex in enumerate(epoch_examples, start=1):
            c_ids = torch.tensor([ex.chosen_input_ids], dtype=torch.long, device=device)
            c_lbs = torch.tensor([ex.chosen_labels], dtype=torch.long, device=device)
            r_ids = torch.tensor([ex.rejected_input_ids], dtype=torch.long, device=device)
            r_lbs = torch.tensor([ex.rejected_labels], dtype=torch.long, device=device)

            # 1. Reference log-probs with adapter disabled (0 extra VRAM for ref model + masked lm_head!)
            with torch.no_grad(), model.disable_adapter(), autocast_ctx():
                ref_c_logp, _ = compute_masked_logps_from_model(model, c_ids, c_lbs, average=avg_logp)
                ref_r_logp, _ = compute_masked_logps_from_model(model, r_ids, r_lbs, average=avg_logp)

            # 2. Policy log-probs & backward (two-phase holds only 1 8K graph at a time for 7B QLoRA!)
            chunk_start = ((idx - 1) // grad_accum) * grad_accum
            chunk_denom = min(grad_accum, len(epoch_examples) - chunk_start)
            if two_phase:
                res = two_phase_dpo_rpo_backward(
                    model=model,
                    chosen_ids=c_ids,
                    chosen_labels=c_lbs,
                    rejected_ids=r_ids,
                    rejected_labels=r_lbs,
                    ref_chosen_logp=ref_c_logp,
                    ref_rejected_logp=ref_r_logp,
                    beta=beta,
                    rpo_alpha=rpo_alpha,
                    scale=1.0 / float(chunk_denom),
                    average=avg_logp,
                    autocast_ctx=autocast_ctx,
                )
            else:
                with autocast_ctx():
                    pol_c_logp, chosen_nll = compute_masked_logps_from_model(model, c_ids, c_lbs, average=avg_logp)
                    pol_r_logp, _ = compute_masked_logps_from_model(model, r_ids, r_lbs, average=avg_logp)

                res = compute_dpo_rpo_loss(
                    policy_chosen_logp=pol_c_logp,
                    policy_rejected_logp=pol_r_logp,
                    ref_chosen_logp=ref_c_logp,
                    ref_rejected_logp=ref_r_logp,
                    chosen_nll=chosen_nll,
                    beta=beta,
                    rpo_alpha=rpo_alpha,
                )
                (res["loss"] / chunk_denom).backward()

            for k in accum_metrics:
                accum_metrics[k].append(float(res[k].item()))

            if idx % grad_accum == 0 or idx == len(epoch_examples):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                log_row = {
                    "step": float(global_step),
                    "epoch": float(epoch),
                    "lr": float(scheduler.get_last_lr()[0]),
                }
                for k, vals in accum_metrics.items():
                    log_row[k] = round(sum(vals) / max(1, len(vals)), 5)
                    vals.clear()
                history.append(log_row)
                print(
                    f"[Epoch {epoch} | Step {global_step}/{total_opt_steps}] "
                    f"loss={log_row['loss']:.4f} dpo={log_row['dpo_loss']:.4f} nll={log_row['nll_loss']:.4f} "
                    f"margin={log_row['rewards_margin']:.4f} acc={log_row['rewards_accuracy']:.3f}",
                    flush=True,
                )

    (output_dir / "dpo_train_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"[SAVED] Stage 2 DPO adapter -> {adapter_dir}")

    if cfg.get("save_merged", True):
        merged_dir = output_dir / "final_merged"
        if cfg.get("qlora", False):
            import gc
            from peft import PeftModel

            print("[MERGE] QLoRA lossless offline DPO merge: freeing 4-bit GPU model & merging into BF16 base on CPU...", flush=True)
            del model, optimizer, scheduler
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
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"[SAVED] Stage 2 merged standalone HF weights -> {merged_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Multi-turn Observation-Masked DPO Trainer.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-file", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.train_file:
        cfg["train_file"] = args.train_file
    if args.model_path:
        cfg["model_name_or_path"] = args.model_path
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    _run_dpo_training(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
