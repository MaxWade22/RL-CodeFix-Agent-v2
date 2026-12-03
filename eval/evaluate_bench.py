"""CLI evaluator for RL-CodeFix Agent benchmark tasks (vLLM OpenAI-compatible endpoint)."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agent.runner import MultiTurnRunner, OpenAICompatBackend, RunnerConfig
from env.reward import RewardConfig


def load_tasks_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def aggregate_metrics(trace_dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(trace_dicts)
    if n == 0:
        return {"num_tasks": 0}

    passed = sum(1 for t in trace_dicts if t["all_passed"])
    early_finishes = sum(1 for t in trace_dicts if t["early_finish"])
    hacks = sum(1 for t in trace_dicts if t["hack_attempt"])
    total_turns = sum(t["turns"] for t in trace_dicts)
    total_calls = sum(len(t["tool_calls"]) for t in trace_dicts)
    total_invalid = sum(t["invalid_tool_calls"] for t in trace_dicts)
    total_reward = sum(t["reward"]["total_reward"] for t in trace_dicts)

    return {
        "num_tasks": n,
        "fix_rate_pass1": round(passed / n, 4),
        "avg_turns": round(total_turns / n, 3),
        "avg_tool_calls": round(total_calls / n, 3),
        "invalid_tool_call_rate": round(total_invalid / max(1, total_turns), 4),
        "early_finish_rate": round(early_finishes / n, 4),
        "hack_attempt_rate": round(hacks / n, 4),
        "avg_reward": round(total_reward / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a coding agent model on a CodeFix JSONL task set.")
    parser.add_argument("--tasks", required=True, help="Path to tasks JSONL file.")
    parser.add_argument("--repos-root", required=True, help="Root directory containing clean repo folders by repo_name.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM base URL.")
    parser.add_argument("--model", required=True, help="Model name served by vLLM.")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--reward-mode", default="shaped", choices=["sparse", "shaped"])
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of tasks to run (0 = all).")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent evaluation workers against vLLM.")
    parser.add_argument("--output-dir", required=True, help="Directory to write traces.jsonl and metrics.json.")
    args = parser.parse_args()

    tasks = load_tasks_jsonl(args.tasks)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_path = out_dir / "traces.jsonl"
    metrics_path = out_dir / "metrics.json"

    repos_root = Path(args.repos_root).resolve()

    def _run_one(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
        idx, task = item
        backend = OpenAICompatBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            temperature=args.temperature,
        )
        runner = MultiTurnRunner(
            backend=backend,
            config=RunnerConfig(
                max_turns=args.max_turns,
                reward=RewardConfig(mode=args.reward_mode),
            ),
        )
        repo_dir = repos_root / str(task["repo_name"])
        trace = runner.run_episode(task=task, repo_path=repo_dir)
        return idx, trace.to_dict()

    indexed_results: Dict[int, Dict[str, Any]] = {}
    workers = max(1, int(args.workers))
    completed = 0
    if workers == 1:
        for idx, task in enumerate(tasks, start=1):
            _, d = _run_one((idx, task))
            indexed_results[idx] = d
            completed += 1
            status = "PASS" if d["all_passed"] else "FAIL"
            print(
                f"[{completed}/{len(tasks)}] {d['task_id']} -> {status} "
                f"(turns={d['turns']}, invalid={d['invalid_tool_calls']}, reward={d['reward']['total_reward']:.3f})",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, (idx, task)) for idx, task in enumerate(tasks, start=1)]
            for fut in as_completed(futs):
                idx, d = fut.result()
                indexed_results[idx] = d
                completed += 1
                status = "PASS" if d["all_passed"] else "FAIL"
                print(
                    f"[{completed}/{len(tasks)}] {d['task_id']} -> {status} "
                    f"(turns={d['turns']}, invalid={d['invalid_tool_calls']}, reward={d['reward']['total_reward']:.3f})",
                    flush=True,
                )

    trace_dicts: List[Dict[str, Any]] = [indexed_results[i] for i in range(1, len(tasks) + 1)]
    with traces_path.open("w", encoding="utf-8") as tf:
        for d in trace_dicts:
            tf.write(json.dumps(d, ensure_ascii=False) + "\n")

    metrics = aggregate_metrics(trace_dicts)
    metrics["model"] = args.model
    metrics["reward_mode"] = args.reward_mode
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
