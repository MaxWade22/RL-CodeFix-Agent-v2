"""Stage 1 SFT trajectory synthesis & Rejection Sampling pipeline.

Supports:
1. Multi-worker concurrent Teacher rollout against OpenAI-compatible APIs (DeepSeek,
   DashScope/Qwen, or local vLLM) with safe env/file API-key loading and resume.
2. Strict Rejection Sampling filter retaining only clean, test-passing, zero-hack
   multi-turn trajectories for Assistant-only Loss Mask SFT.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from agent.runner import MultiTurnRunner, OpenAICompatBackend, RunnerConfig
from env.reward import RewardConfig


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return rows
    skipped = 0
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                skipped += 1
                print(f"[WARN] Skipping corrupted JSONL line {lineno} in {p.name}: {exc}", flush=True)
    if skipped:
        print(f"[WARN] Skipped {skipped} corrupted lines while loading {p.name}", flush=True)
    return rows


def resolve_api_key(api_key: str, api_key_env: str, api_key_file: str) -> str:
    """Resolve API key safely from env var or key file without exposing on CLI."""
    if api_key_env:
        val = os.environ.get(api_key_env, "").strip()
        if not val:
            raise ValueError(f"Environment variable '{api_key_env}' is not set or empty.")
        return val
    if api_key_file:
        text = Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
        # Handle either raw key line or KEY=VALUE / export KEY=VALUE files.
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "=" in s:
                s = s.split("=", 1)[1].strip().strip('"').strip("'")
            if s:
                return s
        raise ValueError(f"No API key found in {api_key_file}")
    return api_key


def filter_rejection_sampling(
    raw_traces: Sequence[Dict[str, Any]],
    max_invalid_calls: int = 0,
    max_turns: int = 10,
    max_trajs_per_task: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply strict Rejection Sampling to select clean passing multi-turn trajectories."""
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    total_raw = len(raw_traces)
    passed_raw = 0
    rejected_reasons: Dict[str, int] = defaultdict(int)

    for tr in raw_traces:
        if tr.get("error"):
            rejected_reasons["api_error"] += 1
            continue
        if tr.get("hack_attempt"):
            rejected_reasons["hack_attempt"] += 1
            continue
        if not tr.get("all_passed"):
            rejected_reasons["tests_failed"] += 1
            continue
        passed_raw += 1
        if not tr.get("finished_explicitly"):
            rejected_reasons["not_finished_explicitly"] += 1
            continue
        if int(tr.get("invalid_tool_calls", 0)) > max_invalid_calls:
            rejected_reasons["invalid_tool_calls"] += 1
            continue
        if int(tr.get("turns", 999)) > max_turns:
            rejected_reasons["exceeded_max_turns"] += 1
            continue
        by_task[str(tr["task_id"])].append(tr)

    selected: List[Dict[str, Any]] = []
    for task_id in sorted(by_task.keys()):
        candidates = by_task[task_id]
        candidates.sort(
            key=lambda x: (
                -float(x.get("reward", {}).get("total_reward", 0.0)),
                int(x.get("turns", 999)),
            )
        )
        seen_signatures: Set[str] = set()
        kept_for_task = 0
        for cand in candidates:
            assistant_sig = "\n".join(
                m["content"] for m in cand.get("messages", []) if m.get("role") == "assistant"
            )
            if assistant_sig in seen_signatures:
                continue
            seen_signatures.add(assistant_sig)
            selected.append(
                {
                    "task_id": cand["task_id"],
                    "repo_name": cand.get("repo_name", ""),
                    "sample_idx": cand.get("sample_idx", 0),
                    "turns": cand["turns"],
                    "invalid_tool_calls": cand["invalid_tool_calls"],
                    "reward": float(cand.get("reward", {}).get("total_reward", 0.0)),
                    "teacher_model": cand.get("teacher_model", ""),
                    "messages": cand["messages"],
                }
            )
            kept_for_task += 1
            if kept_for_task >= max_trajs_per_task:
                break

    unique_tasks_seen = len({str(tr["task_id"]) for tr in raw_traces})
    stats = {
        "total_raw_rollouts": total_raw,
        "unique_tasks_attempted": unique_tasks_seen,
        "raw_passed_rollouts": passed_raw,
        "unique_tasks_solved_clean": len(by_task),
        "selected_sft_trajectories": len(selected),
        "task_solve_rate_clean": round(len(by_task) / max(1, unique_tasks_seen), 4),
        "avg_selected_turns": round(
            sum(x["turns"] for x in selected) / max(1, len(selected)), 3
        ),
        "rejected_reasons": dict(rejected_reasons),
    }
    return selected, stats


def run_teacher_synthesis(
    tasks: Sequence[Dict[str, Any]],
    repos_root: Path,
    base_url: str,
    model: str,
    api_key: str,
    samples_per_task: int,
    max_turns: int,
    raw_out_path: Path,
    workers: int = 1,
    use_native_tools: bool = False,
    max_tokens: int = 2048,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """Run concurrent multi-sample teacher rollouts with thread-safe JSONL persistence."""
    existing = load_jsonl(raw_out_path) if resume else []
    done_keys: Set[Tuple[str, int]] = {
        (str(row["task_id"]), int(row.get("sample_idx", 0)))
        for row in existing
        if not row.get("error")
    }
    solved_tasks: Set[str] = {
        str(row["task_id"])
        for row in existing
        if row.get("all_passed")
        and not row.get("hack_attempt")
        and int(row.get("invalid_tool_calls", 0)) == 0
        and row.get("finished_explicitly")
    }

    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume and raw_out_path.exists() else "w"
    all_rows = list(existing)
    write_lock = threading.Lock()
    completed_tasks = 0
    total_tasks = len(tasks)

    with raw_out_path.open(mode, encoding="utf-8") as f:
        def _process_one_task(task: Dict[str, Any]) -> None:
            nonlocal completed_tasks
            task_id = str(task["task_id"])
            repo_dir = repos_root / str(task["repo_name"])
            local_solved = task_id in solved_tasks

            for s_idx in range(samples_per_task):
                if (task_id, s_idx) in done_keys:
                    continue
                if s_idx > 0 and local_solved:
                    break

                temp = 0.0 if s_idx == 0 else 0.7
                backend = OpenAICompatBackend(
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    temperature=temp,
                    max_tokens=max_tokens,
                    use_native_tools=use_native_tools,
                )
                runner = MultiTurnRunner(
                    backend=backend,
                    config=RunnerConfig(
                        max_turns=max_turns,
                        reward=RewardConfig(mode="shaped"),
                    ),
                )
                try:
                    trace = runner.run_episode(task=task, repo_path=repo_dir)
                    row = trace.to_dict()
                    row["sample_idx"] = s_idx
                    row["temperature"] = temp
                    row["teacher_model"] = model
                    is_clean_pass = (
                        trace.all_passed
                        and not trace.hack_attempt
                        and trace.invalid_tool_calls == 0
                        and trace.finished_explicitly
                    )
                    if is_clean_pass:
                        local_solved = True
                    status = "CLEAN_PASS" if is_clean_pass else ("PASS_NOISY" if trace.all_passed else "FAIL")
                    log_line = (
                        f"[s={s_idx} T={temp}] {task_id} -> {status} "
                        f"(turns={trace.turns}, invalid={trace.invalid_tool_calls}, reward={trace.reward.total_reward:.3f})"
                    )
                except Exception as exc:
                    row = {
                        "task_id": task_id,
                        "repo_name": str(task.get("repo_name", "")),
                        "sample_idx": s_idx,
                        "temperature": temp,
                        "teacher_model": model,
                        "all_passed": False,
                        "hack_attempt": False,
                        "finished_explicitly": False,
                        "invalid_tool_calls": 0,
                        "turns": 0,
                        "error": str(exc)[:400],
                    }
                    log_line = f"[s={s_idx} T={temp}] {task_id} -> ERROR ({exc})"

                with write_lock:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    all_rows.append(row)
                    print(log_line, flush=True)

            with write_lock:
                completed_tasks += 1
                if completed_tasks % 10 == 0 or completed_tasks == total_tasks:
                    print(f"=== Progress: {completed_tasks}/{total_tasks} tasks processed ===", flush=True)

        if workers <= 1:
            for t in tasks:
                _process_one_task(t)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_process_one_task, t) for t in tasks]
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()

    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 SFT trajectory synthesis & Rejection Sampling.")
    parser.add_argument("--mode", choices=["synthesize", "filter"], default="synthesize")
    parser.add_argument("--tasks", default="", help="Train tasks JSONL (required for synthesize).")
    parser.add_argument("--repos-root", default="", help="Repos root directory (required for synthesize).")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--api-key-env", default="", help="Read API key from environment variable name.")
    parser.add_argument("--api-key-file", default="", help="Read API key from local file path.")
    parser.add_argument("--samples-per-task", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--native-tools", action="store_true", help="Use OpenAI native tools schema and canonicalize output.")
    parser.add_argument("--max-invalid-calls", type=int, default=0)
    parser.add_argument("--max-trajs-per-task", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--raw-traces", default="", help="Existing raw_teacher_traces.jsonl (for filter mode).")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = Path(args.raw_traces) if args.raw_traces else (out_dir / "raw_teacher_traces.jsonl")

    if args.mode == "synthesize":
        if not args.tasks or not args.repos_root:
            raise ValueError("--tasks and --repos-root are required in synthesize mode.")
        key = resolve_api_key(args.api_key, args.api_key_env, args.api_key_file)
        tasks = load_jsonl(args.tasks)
        if args.limit > 0:
            tasks = tasks[: args.limit]
        raw_rows = run_teacher_synthesis(
            tasks=tasks,
            repos_root=Path(args.repos_root).resolve(),
            base_url=args.base_url,
            model=args.model,
            api_key=key,
            samples_per_task=args.samples_per_task,
            max_turns=args.max_turns,
            raw_out_path=raw_path,
            workers=max(1, args.workers),
            use_native_tools=args.native_tools,
            max_tokens=args.max_tokens,
            resume=not args.no_resume,
        )
    else:
        raw_rows = load_jsonl(raw_path)

    selected, stats = filter_rejection_sampling(
        raw_traces=raw_rows,
        max_invalid_calls=args.max_invalid_calls,
        max_turns=args.max_turns,
        max_trajs_per_task=args.max_trajs_per_task,
    )

    sft_path = out_dir / "sft_train.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats_path = out_dir / "sft_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Rejection Sampling Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
