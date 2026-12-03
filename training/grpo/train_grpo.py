"""Stage 3 Multi-turn Observation-Masked GRPO (+ DAPO Clip-Higher + k3 KL) Trainer.

Implements true on-policy multi-turn RLVR (Reinforcement Learning with Verifiable Rewards)
for single-GPU 24GB/32GB workstations (RTX 4090 / RTX 5090) via phased execution:
  1. Rollout phase: launches a clean vLLM subprocess (from any separate vLLM virtualenv,
     avoiding PyTorch/CUDA version conflicts between vLLM and training envs), samples
     G=8 stochastic multi-turn trajectories per Goldilocks task with sandbox verification,
     then terminates vLLM to release 100% GPU VRAM.
  2. Update phase: loads the policy model + LoRA adapter (reusing Stage 1/2 merged weights
     as the frozen KL reference via PEFT ``model.disable_adapter()`` -> 0 extra ref VRAM!),
     computes group-normalized advantages, filters zero-variance groups, caches exact
     old policy token log-probs, and runs clipped GRPO / DAPO updates using masked-position
     ``lm_head`` projection (strictly masking all system/user/tool observation tokens).
  3. Exports merged standalone HF weights after each iteration for the next on-policy rollout.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from data_pipeline.build_sft_data import load_jsonl
from data_pipeline.difficulty_filter import run_k_rollouts
from training.check_loss_mask import (
    IGNORE_INDEX,
    build_qwen_chat_loss_mask,
    verify_assistant_only_mask,
)


@dataclass
class PreparedGRPOTrajectory:
    task_id: str
    reward: float
    advantage: float
    all_passed: bool
    hack_attempt: bool
    input_ids: List[int]
    labels: List[int]
    supervised_tokens: int


def compute_group_advantages(
    rollouts: Sequence[Dict[str, Any]],
    std_eps: float = 1e-6,
    drop_zero_variance: bool = True,
) -> Tuple[List[Tuple[Dict[str, Any], float]], Dict[str, Any]]:
    """Compute intra-group normalized GRPO advantages A_i = (R_i - mean(R)) / (std(R) + eps).

    Groups where all G trajectories receive identical reward (zero variance, e.g. all-0 or
    all-pass with identical score) contribute zero gradient and are optionally skipped.
    """
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for row in rollouts:
        if row.get("error") or not row.get("messages"):
            continue
        tid = str(row["task_id"])
        by_task.setdefault(tid, []).append(row)

    scored: List[Tuple[Dict[str, Any], float]] = []
    total_groups = len(by_task)
    zero_var_groups = 0
    kept_groups = 0
    all_rewards: List[float] = []
    pass_count = 0

    for tid, group in sorted(by_task.items()):
        rewards = []
        for r in group:
            rw = r.get("reward", 0.0)
            val = float(rw.get("total_reward", 0.0)) if isinstance(rw, dict) else float(rw)
            rewards.append(val)
            all_rewards.append(val)
            if r.get("all_passed") and not r.get("hack_attempt"):
                pass_count += 1

        mean_r = sum(rewards) / max(1, len(rewards))
        var_r = sum((v - mean_r) ** 2 for v in rewards) / max(1, len(rewards))
        std_r = math.sqrt(var_r)

        if std_r < 1e-8:
            zero_var_groups += 1
            if drop_zero_variance:
                continue

        kept_groups += 1
        denom = std_r + std_eps
        for row, val in zip(group, rewards):
            adv = (val - mean_r) / denom
            scored.append((row, adv))

    stats = {
        "total_rollouts": len(all_rewards),
        "total_groups": total_groups,
        "kept_groups": kept_groups,
        "zero_variance_groups_skipped": zero_var_groups,
        "zero_variance_ratio": round(zero_var_groups / max(1, total_groups), 4),
        "kept_trajectories": len(scored),
        "rollout_pass_rate": round(pass_count / max(1, len(all_rewards)), 4),
        "rollout_mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
    }
    return scored, stats


def prepare_grpo_examples(
    scored_rollouts: Sequence[Tuple[Dict[str, Any], float]],
    tokenizer: Any,
    max_seq_len: int = 8192,
    verify_first_n: int = 5,
) -> Tuple[List[PreparedGRPOTrajectory], Dict[str, Any]]:
    """Tokenize multi-turn GRPO rollouts with strict Assistant-only observation masking."""
    prepared: List[PreparedGRPOTrajectory] = []
    dropped_over_len = 0
    dropped_empty = 0

    for idx, (row, adv) in enumerate(scored_rollouts):
        msgs = row.get("messages") or []
        if not msgs:
            dropped_empty += 1
            continue
        ids, lbs, spans = build_qwen_chat_loss_mask(msgs, tokenizer)
        if idx < verify_first_n:
            verify_assistant_only_mask(ids, lbs, spans, tokenizer)
        if len(ids) > max_seq_len:
            dropped_over_len += 1
            continue
        sup = sum(1 for lb in lbs if lb != IGNORE_INDEX)
        if sup == 0:
            dropped_empty += 1
            continue
        rw = row.get("reward", 0.0)
        rw_val = float(rw.get("total_reward", 0.0)) if isinstance(rw, dict) else float(rw)
        prepared.append(
            PreparedGRPOTrajectory(
                task_id=str(row["task_id"]),
                reward=rw_val,
                advantage=float(adv),
                all_passed=bool(row.get("all_passed", False)),
                hack_attempt=bool(row.get("hack_attempt", False)),
                input_ids=ids,
                labels=lbs,
                supervised_tokens=sup,
            )
        )

    stats = {
        "input_scored": len(scored_rollouts),
        "kept_trajectories": len(prepared),
        "dropped_over_max_seq_len": dropped_over_len,
        "dropped_empty": dropped_empty,
    }
    return prepared, stats


def _extract_backbone_and_lm_head(model: Any) -> Tuple[Any, Any]:
    m = model
    if hasattr(m, "module"):
        m = m.module
    if hasattr(m, "peft_config") and hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    return m.model, m.lm_head


def compute_masked_token_logps_from_model(
    model: Any,
    input_ids: Any,
    labels: Any,
    attention_mask: Any = None,
) -> Any:
    """Return 1D tensor of log-probs ONLY at supervised Assistant token positions (N_sup,).

    Uses masked-position ``lm_head`` slicing to cut 8K VRAM by ~10x with exact gradients.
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

    if not sup_mask.any():
        return hidden.new_zeros((0,), dtype=torch.float32)

    active_h = shift_hidden[sup_mask].to(lm_head.weight.dtype)  # (N_sup, H)
    active_y = shift_labels[sup_mask]  # (N_sup,)
    active_logits = lm_head(active_h).float()  # (N_sup, V)
    log_probs = F.log_softmax(active_logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=active_y.unsqueeze(-1)).squeeze(-1)


def adjust_lr_for_kl(
    current_lr: float,
    mean_kl: float,
    kl_target_max: float = 0.08,
    min_lr: float = 1e-6,
) -> float:
    """Dampen RL learning rate when Schulman k3 KL exceeds the safe drift threshold."""
    if kl_target_max > 0.0 and mean_kl > kl_target_max:
        return max(min_lr, current_lr * 0.5)
    return current_lr


def compute_grpo_token_loss(
    policy_logps: Any,
    old_logps: Any,
    ref_logps: Any,
    advantage: float,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_beta: float = 0.04,
) -> Dict[str, Any]:
    """Compute token-level GRPO + DAPO asymmetric Clip-Higher + Schulman k3 KL loss.

    Args:
        policy_logps: Current policy assistant-token log-probs ``(N_sup,)``.
        old_logps: Detached sampling policy assistant-token log-probs ``(N_sup,)``.
        ref_logps: Detached reference policy assistant-token log-probs ``(N_sup,)``.
        advantage: Scalar group-normalized advantage for this trajectory.
        clip_low: Lower PPO clip epsilon (default 0.2).
        clip_high: Upper DAPO Clip-Higher epsilon (default 0.28) to preserve exploration.
        kl_beta: KL penalty coefficient against frozen reference policy.
    """
    import torch

    if policy_logps.numel() == 0:
        zero = policy_logps.sum() * 0.0
        return {
            "loss": zero,
            "pg_loss": zero.detach(),
            "kl": zero.detach(),
            "clip_frac": zero.detach(),
            "mean_ratio": zero.detach() + 1.0,
        }

    log_ratio = (policy_logps - old_logps).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv_t = torch.tensor(float(advantage), dtype=policy_logps.dtype, device=policy_logps.device)

    surr1 = ratio * adv_t
    surr2 = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv_t
    pg_loss = -torch.minimum(surr1, surr2).mean()

    # Non-negative low-variance Schulman k3 KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
    log_ref_diff = (ref_logps - policy_logps).clamp(-20.0, 20.0)
    kl_per_tok = torch.exp(log_ref_diff) - log_ref_diff - 1.0
    kl_mean = kl_per_tok.mean()

    total_loss = pg_loss + (kl_beta * kl_mean)
    clipped = ((ratio < (1.0 - clip_low)) | (ratio > (1.0 + clip_high))).float().mean()

    return {
        "loss": total_loss,
        "pg_loss": pg_loss.detach(),
        "kl": kl_mean.detach(),
        "clip_frac": clipped.detach(),
        "mean_ratio": ratio.detach().mean(),
    }


def _wait_for_vllm(base_url: str, served_name: str, proc: subprocess.Popen[Any], timeout_sec: int = 180) -> None:
    models_url = base_url.rstrip("/") + "/models"
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM process exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(models_url, timeout=3) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if served_name in body:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM did not become healthy at {models_url} within {timeout_sec}s")


def _stop_process_tree(proc: Optional[subprocess.Popen[Any]]) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    for _ in range(20):
        if proc.poll() is not None:
            return
        time.sleep(0.5)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _clamp_vllm_mem_util(requested: float, min_cushion_mb: float = 2000.0) -> float:
    """Dynamically cap vLLM gpu_memory_utilization so we leave a safe VRAM cushion."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        free_mb, total_mb = [float(x.strip()) for x in out.split(",")]
        safe = max(0.45, (free_mb - min_cushion_mb) / total_mb)
        return round(min(requested, safe), 2)
    except Exception:
        return requested


def _run_vllm_rollout_phase(
    model_dir: Path,
    tasks: Sequence[Dict[str, Any]],
    repos_root: Path,
    rollouts_path: Path,
    vllm_bin: str,
    port: int,
    group_size: int,
    temperature: float,
    max_turns: int,
    workers: int,
    gpu_mem_util: float,
    max_model_len: int,
    vllm_log_path: Path,
    reward_mode: str = "shaped",
    max_num_seqs: int = 0,
) -> List[Dict[str, Any]]:
    served_name = f"grpo-policy-p{port}"
    base_url = f"http://127.0.0.1:{port}/v1"
    vllm_log_path.parent.mkdir(parents=True, exist_ok=True)
    effective_util = _clamp_vllm_mem_util(gpu_mem_util)
    print(f"[vLLM Rollout] model={model_dir} port={port} gpu_mem_util={effective_util}", flush=True)
    cmd = [
        vllm_bin,
        "serve",
        str(model_dir),
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(effective_util),
        "--enable-prefix-caching",
        "--enforce-eager",
    ]
    if max_num_seqs > 0:
        cmd.extend(["--max-num-seqs", str(max_num_seqs)])
    proc: Optional[subprocess.Popen[Any]] = None
    with vllm_log_path.open("w", encoding="utf-8") as lf:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            _wait_for_vllm(base_url, served_name, proc, timeout_sec=180)
            rollouts = run_k_rollouts(
                tasks=tasks,
                repos_root=repos_root,
                base_url=base_url,
                model=served_name,
                api_key="EMPTY",
                k_samples=group_size,
                temperature=temperature,
                max_turns=max_turns,
                rollouts_path=rollouts_path,
                workers=workers,
                resume=False,
                reward_mode=reward_mode,
            )
            return rollouts
        finally:
            _stop_process_tree(proc)
            time.sleep(3.0)  # Give CUDA driver a moment to reclaim VRAM cleanly


def _run_policy_update_worker(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one GRPO policy update + lossless merge inside an isolated subprocess.

    Running the PyTorch/bitsandbytes update in a short-lived child process guarantees
    that the OS reclaims 100% of CUDA context & allocator memory before the next vLLM
    rollout phase (critical for 7B BF16 vLLM on 24GB GPUs).
    """
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = spec["cfg"]
    it = int(spec["iter"])
    num_iterations = int(spec["num_iterations"])
    current_lr = float(spec["current_lr"])
    init_model_path = Path(spec["init_model_path"])
    current_merged_dir = Path(spec["current_merged_dir"])
    current_adapter_dir = Path(spec["current_adapter_dir"]) if spec.get("current_adapter_dir") else None
    opt_state_path = Path(spec["opt_state_path"])
    iter_dir = Path(spec["iter_dir"])
    rollouts_path = Path(spec["rollouts_path"])

    persist_lora = bool(cfg.get("persist_lora_across_iters", True))
    use_qlora = bool(cfg.get("qlora", False))
    ppo_epochs = int(cfg.get("ppo_epochs", 1))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 16))
    clip_low = float(cfg.get("clip_low", 0.2))
    clip_high = float(cfg.get("clip_high", 0.28))
    kl_beta = float(cfg.get("kl_beta", 0.04))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    max_seq_len = int(cfg.get("max_seq_len", 8192))
    kl_anchor = str(cfg.get("kl_anchor", "init"))
    seed = int(cfg.get("seed", 42)) + it * 1009

    tokenizer = AutoTokenizer.from_pretrained(str(init_model_path), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rollouts = load_jsonl(rollouts_path)
    scored, adv_stats = compute_group_advantages(rollouts, drop_zero_variance=True)
    prepared, prep_stats = prepare_grpo_examples(
        scored, tokenizer=tokenizer, max_seq_len=max_seq_len, verify_first_n=3
    )
    print(f"[GRPO Iter {it}] Advantage Stats: {json.dumps(adv_stats)}", flush=True)
    print(f"[GRPO Iter {it}] Tokenization Stats: {json.dumps(prep_stats)}", flush=True)

    if not prepared:
        print(f"[GRPO Iter {it}] All groups had zero variance; skipping policy update.", flush=True)
        return {
            "updated": False,
            "adv_stats": adv_stats,
            "prep_stats": prep_stats,
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if device.type == "cuda"
        else contextlib.nullcontext
    )
    rng = random.Random(seed)

    print(
        f"========== [GRPO Iter {it}/{num_iterations}] Policy Update Phase "
        f"(persist_lora={persist_lora}, qlora={use_qlora}, lr={current_lr:.2e}) ==========",
        flush=True,
    )
    load_base_path = init_model_path if persist_lora else current_merged_dir
    if use_qlora:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        q_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            str(load_base_path),
            dtype=torch.bfloat16,
            attn_implementation=cfg.get("attn_implementation", "sdpa"),
            quantization_config=q_cfg,
            device_map={"": 0},
            trust_remote_code=True,
        )
        base_model.config.use_cache = False
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        if hasattr(base_model, "model") and hasattr(base_model.model, "embed_tokens"):
            base_model.model.embed_tokens.to(torch.bfloat16)
        if hasattr(base_model, "lm_head"):
            base_model.lm_head.to(torch.bfloat16)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            str(load_base_path),
            dtype=torch.bfloat16,
            attn_implementation=cfg.get("attn_implementation", "sdpa"),
            trust_remote_code=True,
        )
        base_model.config.use_cache = False
        if cfg.get("gradient_checkpointing", True):
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if persist_lora and current_adapter_dir is not None and current_adapter_dir.exists():
        model = PeftModel.from_pretrained(base_model, str(current_adapter_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=int(cfg.get("lora_r", 32)),
            lora_alpha=int(cfg.get("lora_alpha", 64)),
            lora_dropout=float(cfg.get("lora_dropout", 0.0)),
            target_modules=cfg.get("lora_target_modules", "all-linear"),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)

    if not use_qlora:
        if cfg.get("gradient_checkpointing", True) and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.to(device)

    cached_ref_logps: List[torch.Tensor] = []
    cached_old_logps: List[torch.Tensor] = []
    model.eval()
    with torch.no_grad(), model.disable_adapter(), autocast_ctx():
        for ex in prepared:
            x = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
            y = torch.tensor([ex.labels], dtype=torch.long, device=device)
            cached_ref_logps.append(compute_masked_token_logps_from_model(model, x, y).detach().cpu())

    if persist_lora and current_adapter_dir is not None and current_adapter_dir.exists():
        with torch.no_grad(), autocast_ctx():
            for ex in prepared:
                x = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
                y = torch.tensor([ex.labels], dtype=torch.long, device=device)
                cached_old_logps.append(compute_masked_token_logps_from_model(model, x, y).detach().cpu())
    else:
        cached_old_logps = cached_ref_logps

    if kl_anchor == "proximal":
        cached_ref_logps = cached_old_logps

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # Native FP32 AdamW on LoRA params (~0.64 GB for 7B r=32) avoids bitsandbytes PagedAdamW8bit
    # C++ state-pointer crashes across isolated subprocess reloads while preserving FP32 precision.
    optimizer: Any = torch.optim.AdamW(
        trainable_params,
        lr=current_lr,
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )
    if persist_lora and opt_state_path.exists():
        try:
            try:
                opt_sd = torch.load(str(opt_state_path), map_location=device, weights_only=True)
            except Exception:
                opt_sd = torch.load(str(opt_state_path), map_location=device, weights_only=False)
            optimizer.load_state_dict(opt_sd)
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr
        except Exception as exc:
            print(f"[WARN] Could not restore optimizer state ({exc}); starting fresh optimizer.", flush=True)

    model.train()
    optimizer.zero_grad()

    iter_losses: List[float] = []
    iter_kls: List[float] = []
    iter_clips: List[float] = []

    for ep in range(ppo_epochs):
        order = list(range(len(prepared)))
        rng.shuffle(order)
        for step_i, ex_idx in enumerate(order, start=1):
            ex = prepared[ex_idx]
            old_lp = cached_old_logps[ex_idx].to(device)
            ref_lp = cached_ref_logps[ex_idx].to(device)
            x = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
            y = torch.tensor([ex.labels], dtype=torch.long, device=device)

            with autocast_ctx():
                pol_lp = compute_masked_token_logps_from_model(model, x, y)
            res = compute_grpo_token_loss(
                policy_logps=pol_lp,
                old_logps=old_lp,
                ref_logps=ref_lp,
                advantage=ex.advantage,
                clip_low=clip_low,
                clip_high=clip_high,
                kl_beta=kl_beta,
            )
            chunk_start = ((step_i - 1) // grad_accum) * grad_accum
            chunk_denom = min(grad_accum, len(order) - chunk_start)
            (res["loss"] / chunk_denom).backward()

            iter_losses.append(float(res["loss"].item()))
            iter_kls.append(float(res["kl"].item()))
            iter_clips.append(float(res["clip_frac"].item()))

            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

    peak_gb = 0.0
    if device.type == "cuda":
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        print(f"[GRPO Iter {it}] Peak update VRAM: {peak_gb:.2f} GB", flush=True)

    next_adapter_dir = iter_dir / "adapter"
    if persist_lora or use_qlora:
        model.save_pretrained(str(next_adapter_dir))
        if persist_lora:
            torch.save(optimizer.state_dict(), str(opt_state_path))

    next_merged_dir = iter_dir / "merged"
    if use_qlora:
        print(f"[GRPO Iter {it}] Lossless CPU BF16 merge -> {next_merged_dir} ...", flush=True)
        del model, base_model, optimizer, cached_old_logps, cached_ref_logps
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cpu_base = AutoModelForCausalLM.from_pretrained(
            str(load_base_path),
            dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )
        cpu_peft = PeftModel.from_pretrained(cpu_base, str(next_adapter_dir))
        merged = cpu_peft.merge_and_unload()
        merged.save_pretrained(str(next_merged_dir))
        tokenizer.save_pretrained(str(next_merged_dir))
        del merged, cpu_peft, cpu_base
        gc.collect()
    else:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(next_merged_dir))
        tokenizer.save_pretrained(str(next_merged_dir))
        del merged, model, base_model, optimizer, cached_old_logps, cached_ref_logps
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mean_kl = round(sum(iter_kls) / max(1, len(iter_kls)), 5)
    return {
        "updated": True,
        "adv_stats": adv_stats,
        "prep_stats": prep_stats,
        "kept_after_maxlen": len(prepared),
        "dropped_over_maxlen": prep_stats["dropped_over_max_seq_len"],
        "peak_vram_gb": peak_gb,
        "lr_used": current_lr,
        "mean_loss": round(sum(iter_losses) / max(1, len(iter_losses)), 5),
        "mean_kl": mean_kl,
        "mean_clip_frac": round(sum(iter_clips) / max(1, len(iter_clips)), 5),
        "adapter_dir": str(next_adapter_dir) if (persist_lora or use_qlora) else "",
        "checkpoint": str(next_merged_dir),
    }


def _run_grpo_training(cfg: Dict[str, Any], dry_run: bool = False) -> None:
    # Keep coordinator process completely CUDA-free so vLLM & update subprocesses never fight over VRAM.
    from transformers import AutoTokenizer

    init_model_path = Path(cfg["model_name_or_path"])
    tasks_file = Path(cfg["train_tasks_file"])
    repos_root = Path(cfg["repos_root"]).resolve()
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_jsonl(tasks_file)
    if not tasks:
        raise RuntimeError(f"No tasks found in {tasks_file}")

    tokenizer = AutoTokenizer.from_pretrained(str(init_model_path), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if dry_run:
        print(
            json.dumps(
                {
                    "status": "DRY-RUN PASS",
                    "init_model": str(init_model_path),
                    "num_goldilocks_tasks": len(tasks),
                    "num_iterations": int(cfg.get("num_iterations", 6)),
                    "tasks_per_iter": int(cfg.get("tasks_per_iter", 16)),
                    "group_size": int(cfg.get("group_size", 6)),
                    "clip_low": float(cfg.get("clip_low", 0.2)),
                    "clip_high": float(cfg.get("clip_high", 0.28)),
                    "kl_beta": float(cfg.get("kl_beta", 0.04)),
                    "qlora": bool(cfg.get("qlora", False)),
                },
                indent=2,
            )
        )
        return

    num_iterations = int(cfg.get("num_iterations", 6))
    tasks_per_iter = int(cfg.get("tasks_per_iter", 16))
    group_size = int(cfg.get("group_size", 6))
    lr = float(cfg.get("learning_rate", 2e-6))
    max_turns = int(cfg.get("max_turns", 10))
    temperature = float(cfg.get("rollout_temperature", 0.8))
    rollout_workers = int(cfg.get("rollout_workers", 4))
    vllm_bin = str(cfg.get("vllm_bin", "vllm"))
    vllm_port = int(cfg.get("vllm_port", 18963))
    vllm_gpu_util = float(cfg.get("vllm_gpu_memory_utilization", 0.85))
    vllm_max_len = int(cfg.get("vllm_max_model_len", 16384))
    vllm_max_num_seqs = int(cfg.get("vllm_max_num_seqs", 0))
    reward_mode = str(cfg.get("reward_mode", "shaped"))
    kl_target_max = float(cfg.get("kl_target_max", 0.08))
    kl_stop_max = float(cfg.get("kl_stop_max", 0.25))
    keep_last_n_merged = int(cfg.get("keep_last_n_merged", 2))
    seed = int(cfg.get("seed", 42))

    rng = random.Random(seed)
    current_lr = lr
    current_merged_dir = init_model_path
    current_adapter_dir: Optional[Path] = None
    opt_state_path = output_dir / "optimizer_state.pt"
    persist_lora = bool(cfg.get("persist_lora_across_iters", True))
    history_path = output_dir / "grpo_history.json"
    history: List[Dict[str, Any]] = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history_by_iter = {int(h["iter"]): h for h in history if isinstance(h, dict) and "iter" in h}
    merged_dirs_history: List[Path] = []
    task_queue: List[Dict[str, Any]] = []

    for it in range(1, num_iterations + 1):
        iter_dir = output_dir / f"iter_{it:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        batch_tasks: List[Dict[str, Any]] = []
        target_k = min(tasks_per_iter, len(tasks))
        while len(batch_tasks) < target_k:
            if not task_queue:
                task_queue = list(tasks)
                rng.shuffle(task_queue)
            batch_tasks.append(task_queue.pop())

        existing_merged = iter_dir / "merged"
        existing_adapter = iter_dir / "adapter"
        if it in history_by_iter and (existing_merged / "config.json").exists():
            prev_row = history_by_iter[it]
            current_merged_dir = existing_merged
            if persist_lora and existing_adapter.exists():
                current_adapter_dir = existing_adapter
            merged_dirs_history.append(existing_merged)
            prev_kl = float(prev_row.get("mean_kl", 0.0))
            current_lr = adjust_lr_for_kl(float(prev_row.get("lr_used", current_lr)), prev_kl, kl_target_max=kl_target_max)
            print(
                f"[GRPO Resume] Skipping completed Iter {it}/{num_iterations} "
                f"(pass_rate={prev_row.get('rollout_pass_rate')}, kl={prev_kl:.5f}, next_lr={current_lr:.2e})",
                flush=True,
            )
            continue

        rollouts_path = iter_dir / "rollouts.jsonl"
        expected_rollouts = len(batch_tasks) * group_size
        existing_rollouts = load_jsonl(rollouts_path) if rollouts_path.exists() else []
        if len(existing_rollouts) >= expected_rollouts:
            print(
                f"\n========== [GRPO Iter {it}/{num_iterations}] Reusing {len(existing_rollouts)} cached rollouts ==========",
                flush=True,
            )
        else:
            print(
                f"\n========== [GRPO Iter {it}/{num_iterations}] Rollout Phase "
                f"({len(batch_tasks)} tasks x G={group_size}, lr={current_lr:.2e}) ==========",
                flush=True,
            )
            _run_vllm_rollout_phase(
                model_dir=current_merged_dir,
                tasks=batch_tasks,
                repos_root=repos_root,
                rollouts_path=rollouts_path,
                vllm_bin=vllm_bin,
                port=vllm_port,
                group_size=group_size,
                temperature=temperature,
                max_turns=max_turns,
                workers=rollout_workers,
                gpu_mem_util=vllm_gpu_util,
                max_model_len=vllm_max_len,
                vllm_log_path=iter_dir / "vllm.log",
                reward_mode=reward_mode,
                max_num_seqs=vllm_max_num_seqs,
            )

        # Spawn isolated child process for PyTorch/bitsandbytes update + CPU merge so OS reclaims 100% VRAM.
        spec_path = iter_dir / "update_spec.json"
        result_path = iter_dir / "update_result.json"
        spec = {
            "cfg": cfg,
            "iter": it,
            "num_iterations": num_iterations,
            "current_lr": current_lr,
            "init_model_path": str(init_model_path),
            "current_merged_dir": str(current_merged_dir),
            "current_adapter_dir": str(current_adapter_dir) if current_adapter_dir is not None else "",
            "opt_state_path": str(opt_state_path),
            "iter_dir": str(iter_dir),
            "rollouts_path": str(rollouts_path),
            "result_path": str(result_path),
        }
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "training.grpo.train_grpo", "--update-worker-spec", str(spec_path)],
            check=False,
        )
        if proc.returncode != 0 or not result_path.exists():
            raise RuntimeError(f"GRPO Iter {it} policy update worker failed with code {proc.returncode}")
        time.sleep(2.0)  # Let CUDA driver finish reclaiming child process VRAM

        worker_res = json.loads(result_path.read_text(encoding="utf-8"))
        adv_stats = worker_res["adv_stats"]
        if not worker_res.get("updated", False):
            history.append({"iter": it, **adv_stats, "updated": False})
            (output_dir / "grpo_history.json").write_text(
                json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            continue

        if persist_lora and worker_res.get("adapter_dir"):
            current_adapter_dir = Path(worker_res["adapter_dir"])
        next_merged_dir = Path(worker_res["checkpoint"])
        current_merged_dir = next_merged_dir
        merged_dirs_history.append(next_merged_dir)

        if keep_last_n_merged > 0 and len(merged_dirs_history) > keep_last_n_merged:
            old_dir = merged_dirs_history.pop(0)
            if old_dir != current_merged_dir and old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)
                print(f"[DISK HYGIENE] Pruned older merged dir {old_dir} (adapter preserved)", flush=True)

        mean_kl = float(worker_res["mean_kl"])
        row_log = {
            "iter": it,
            **adv_stats,
            "kept_after_maxlen": int(worker_res["kept_after_maxlen"]),
            "dropped_over_maxlen": int(worker_res["dropped_over_maxlen"]),
            "peak_vram_gb": float(worker_res.get("peak_vram_gb", 0.0)),
            "updated": True,
            "lr_used": current_lr,
            "mean_loss": float(worker_res["mean_loss"]),
            "mean_kl": mean_kl,
            "mean_clip_frac": float(worker_res["mean_clip_frac"]),
            "checkpoint": str(next_merged_dir),
        }
        history.append(row_log)
        (output_dir / "grpo_history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[GRPO Iter {it}] DONE: pass_rate={row_log['rollout_pass_rate']:.3f} "
            f"reward={row_log['rollout_mean_reward']:.4f} kl={row_log['mean_kl']:.5f} "
            f"clip={row_log['mean_clip_frac']:.4f} kept={row_log['kept_after_maxlen']}/{adv_stats['kept_trajectories']}",
            flush=True,
        )

        if kl_stop_max > 0.0 and mean_kl > kl_stop_max:
            print(
                f"[KL-STOP] mean_kl={mean_kl:.4f} exceeded kl_stop_max={kl_stop_max:.4f}; "
                "halting early to protect cross-repo generalization.",
                flush=True,
            )
            break
        new_lr = adjust_lr_for_kl(current_lr, mean_kl, kl_target_max=kl_target_max)
        if new_lr < current_lr:
            print(
                f"[KL-GUARD] mean_kl={mean_kl:.4f} > kl_target_max={kl_target_max:.4f}; "
                f"damping lr {current_lr:.2e} -> {new_lr:.2e}",
                flush=True,
            )
            current_lr = new_lr

    final_link = output_dir / "final_merged"
    if final_link.exists() or final_link.is_symlink():
        if final_link.is_symlink():
            final_link.unlink()
    if current_merged_dir != init_model_path and not final_link.exists():
        try:
            final_link.symlink_to(current_merged_dir)
        except OSError:
            pass
    print(f"[SAVED] Stage 3 GRPO final policy -> {current_merged_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Multi-turn Observation-Masked GRPO Trainer.")
    parser.add_argument("--config", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--train-tasks", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--update-worker-spec", default="", help="Internal JSON spec for isolated update subprocess.")
    args = parser.parse_args()

    if args.update_worker_spec:
        spec = json.loads(Path(args.update_worker_spec).read_text(encoding="utf-8"))
        res = _run_policy_update_worker(spec)
        Path(spec["result_path"]).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    if not args.config:
        raise ValueError("--config is required unless --update-worker-spec is provided.")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.model_path:
        cfg["model_name_or_path"] = args.model_path
    if args.train_tasks:
        cfg["train_tasks_file"] = args.train_tasks
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    _run_grpo_training(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
