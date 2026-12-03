"""Pass@K dynamic difficulty filtering for GRPO Goldilocks Zone calibration.

Runs K sampled rollouts per training task against a vLLM-served Stage 1 SFT policy,
logs all trajectories (reusable for Stage 2 Badcase DPO construction), and filters
out all-0 (too hard) and all-K (too easy) tasks so GRPO receives non-zero intra-group
advantage variance.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from agent.runner import MultiTurnRunner, OpenAICompatBackend, RunnerConfig
from data_pipeline.build_sft_data import load_jsonl, resolve_api_key
from env.reward import RewardConfig


def partition_by_difficulty(
    tasks: Sequence[Dict[str, Any]],
    rollouts: Sequence[Dict[str, Any]],
    k_samples: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Keep tasks with 1 <= pass_count <= k_samples - 1 for GRPO Goldilocks Zone."""
    passes_by_task: Dict[str, int] = defaultdict(int)
    attempts_by_task: Dict[str, int] = defaultdict(int)

    for row in rollouts:
        tid = str(row["task_id"])
        attempts_by_task[tid] += 1
        if row.get("all_passed") and not row.get("hack_attempt"):
            passes_by_task[tid] += 1

    goldilocks: List[Dict[str, Any]] = []
    hist: Counter[int] = Counter()
    all_zero = 0
    all_pass = 0
    incomplete = 0

    for task in tasks:
        tid = str(task["task_id"])
        att = attempts_by_task.get(tid, 0)
        if att == 0:
            incomplete += 1
            continue
        p = passes_by_task.get(tid, 0)
        hist[p] += 1
        if p == 0:
            all_zero += 1
        elif p >= min(k_samples, att):
            all_pass += 1
        else:
            enriched = dict(task)
            enriched["sft_pass_count"] = p
            enriched["sft_rollout_k"] = att
            enriched["sft_pass_rate"] = round(p / float(att), 4)
            goldilocks.append(enriched)

    evaluated = len(tasks) - incomplete
    zero_var_before = round((all_zero + all_pass) / max(1, evaluated), 4)
    stats = {
        "total_tasks": len(tasks),
        "evaluated_tasks": evaluated,
        "incomplete_tasks": incomplete,
        "k_samples": k_samples,
        "all_zero_too_hard": all_zero,
        "all_pass_too_easy": all_pass,
        "goldilocks_kept": len(goldilocks),
        "goldilocks_ratio": round(len(goldilocks) / max(1, evaluated), 4),
        "zero_variance_group_ratio_before_filter": zero_var_before,
        "pass_count_histogram": {str(k): hist[k] for k in sorted(hist.keys())},
    }
    return goldilocks, stats


def run_k_rollouts(
    tasks: Sequence[Dict[str, Any]],
    repos_root: Path,
    base_url: str,
    model: str,
    api_key: str,
    k_samples: int,
    temperature: float,
    max_turns: int,
    rollouts_path: Path,
    workers: int = 4,
    resume: bool = True,
    reward_mode: str = "shaped",
) -> List[Dict[str, Any]]:
    """Run K stochastic rollouts per training task with thread-safe resume."""
    existing = load_jsonl(rollouts_path) if resume else []
    done_keys: Set[Tuple[str, int]] = {
        (str(row["task_id"]), int(row.get("sample_idx", 0)))
        for row in existing
        if not row.get("error")
    }

    rollouts_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume and rollouts_path.exists() else "w"
    all_rows = list(existing)
    lock = threading.Lock()
    done_tasks = 0

    with rollouts_path.open(mode, encoding="utf-8") as f:
        def _run_task(task: Dict[str, Any]) -> None:
            nonlocal done_tasks
            tid = str(task["task_id"])
            repo_dir = repos_root / str(task["repo_name"])
            task_passes = 0

            for s_idx in range(k_samples):
                if (tid, s_idx) in done_keys:
                    continue
                backend = OpenAICompatBackend(
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    temperature=temperature,
                    max_tokens=1024,
                )
                runner = MultiTurnRunner(
                    backend=backend,
                    config=RunnerConfig(
                        max_turns=max_turns,
                        reward=RewardConfig(mode=reward_mode),
                    ),
                )
                try:
                    trace = runner.run_episode(task=task, repo_path=repo_dir)
                    row = trace.to_dict()
                    row["sample_idx"] = s_idx
                    row["temperature"] = temperature
                    row["policy_model"] = model
                    if trace.all_passed and not trace.hack_attempt:
                        task_passes += 1
                except Exception as exc:
                    row = {
                        "task_id": tid,
                        "repo_name": str(task.get("repo_name", "")),
                        "sample_idx": s_idx,
                        "all_passed": False,
                        "hack_attempt": False,
                        "finished_explicitly": False,
                        "invalid_tool_calls": 0,
                        "turns": 0,
                        "error": str(exc)[:400],
                    }
                with lock:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    all_rows.append(row)

            with lock:
                done_tasks += 1
                if done_tasks % 5 == 0 or done_tasks == len(tasks):
                    print(
                        f"[Pass@{k_samples}] {done_tasks}/{len(tasks)} tasks finished (last={tid}, new_passes={task_passes})",
                        flush=True,
                    )

        if workers <= 1:
            for t in tasks:
                _run_task(t)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_task, t) for t in tasks]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass@K dynamic difficulty filtering for GRPO.")
    parser.add_argument("--mode", choices=["rollout", "filter"], default="rollout")
    parser.add_argument("--tasks", required=True, help="Training tasks JSONL (NEVER use test split!).")
    parser.add_argument("--repos-root", default="")
    parser.add_argument("--base-url", default="http://127.0.0.1:18962/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--api-key-file", default="")
    parser.add_argument("--k-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--rollouts", default="", help="Existing rollout JSONL (for filter mode).")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = Path(args.rollouts) if args.rollouts else (out_dir / f"sft_rollout_k{args.k_samples}.jsonl")

    tasks = load_jsonl(args.tasks)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    if args.mode == "rollout":
        if not args.repos_root:
            raise ValueError("--repos-root is required in rollout mode.")
        key = resolve_api_key(args.api_key, args.api_key_env, args.api_key_file)
        rollouts = run_k_rollouts(
            tasks=tasks,
            repos_root=Path(args.repos_root).resolve(),
            base_url=args.base_url,
            model=args.model,
            api_key=key,
            k_samples=args.k_samples,
            temperature=args.temperature,
            max_turns=args.max_turns,
            rollouts_path=rollouts_path,
            workers=max(1, args.workers),
            resume=not args.no_resume,
        )
    else:
        rollouts = load_jsonl(rollouts_path)

    goldilocks, stats = partition_by_difficulty(tasks=tasks, rollouts=rollouts, k_samples=args.k_samples)
    out_jsonl = out_dir / "grpo_train_goldilocks.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in goldilocks:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats_path = out_dir / "difficulty_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Dynamic Difficulty Filtering Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
