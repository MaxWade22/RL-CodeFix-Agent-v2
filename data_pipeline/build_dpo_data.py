"""Stage 2 DPO preference pair builder mining real SFT model Badcases.

Pairs clean passing trajectories (Chosen) against real SFT failure/violation rollouts
(Rejected) across 4 explicit Badcase categories:
1. hack_attempt (attempting to edit test files)
2. invalid_tool_call (malformed tool call / failed exact-match edit)
3. early_finish (calling finish without verifying passing tests)
4. loop_or_failed_fix (valid calls that exhausted turns or failed unit tests)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from data_pipeline.build_sft_data import load_jsonl


def classify_badcase(trace: Dict[str, Any]) -> str:
    """Classify a suboptimal/failed SFT trajectory into one of 4 Badcase buckets."""
    if trace.get("hack_attempt"):
        return "hack_attempt"
    if trace.get("early_finish"):
        return "early_finish"
    if int(trace.get("invalid_tool_calls", 0)) > 0:
        return "invalid_tool_call"
    return "loop_or_failed_fix"


def _trajectory_reward(trace: Dict[str, Any]) -> float:
    r = trace.get("reward", 0.0)
    if isinstance(r, dict):
        return float(r.get("total_reward", 0.0))
    return float(r)


def _assistant_signature(messages: Sequence[Dict[str, str]]) -> str:
    return "\n".join(m.get("content", "") for m in messages if m.get("role") == "assistant")


def build_dpo_pairs(
    sft_rollouts: Sequence[Dict[str, Any]],
    fallback_chosen_traces: Sequence[Dict[str, Any]] = (),
    min_reward_margin: float = 0.2,
    max_pairs_per_task: int = 3,
    prefer_on_policy_chosen: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Construct (chosen_messages, rejected_messages) preference pairs per task."""
    chosen_pool_on_policy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    chosen_pool_fallback: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rejected_pool: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for tr in fallback_chosen_traces:
        if not tr.get("messages"):
            continue
        chosen_pool_fallback[str(tr["task_id"])].append(tr)

    for tr in sft_rollouts:
        if tr.get("error") or not tr.get("messages"):
            continue
        tid = str(tr["task_id"])
        is_clean_pass = (
            bool(tr.get("all_passed"))
            and not bool(tr.get("hack_attempt"))
            and int(tr.get("invalid_tool_calls", 0)) == 0
            and bool(tr.get("finished_explicitly"))
        )
        if is_clean_pass:
            chosen_pool_on_policy[tid].append(tr)
        else:
            rejected_pool[tid].append(tr)

    pairs: List[Dict[str, Any]] = []
    badcase_counts: Counter[str] = Counter()
    chosen_source_counts: Counter[str] = Counter()
    margins: List[float] = []

    all_tids = sorted(rejected_pool.keys())
    for tid in all_tids:
        on_pol = chosen_pool_on_policy.get(tid, [])
        fb = chosen_pool_fallback.get(tid, [])
        if prefer_on_policy_chosen and on_pol:
            chosen_candidates = on_pol
            chosen_source = "sft_on_policy"
        elif fb:
            chosen_candidates = fb
            chosen_source = "teacher_fallback"
        elif on_pol:
            chosen_candidates = on_pol
            chosen_source = "sft_on_policy"
        else:
            continue

        chosen_candidates = sorted(
            chosen_candidates,
            key=lambda x: (-_trajectory_reward(x), int(x.get("turns", 999))),
        )
        best_chosen = chosen_candidates[0]
        chosen_r = _trajectory_reward(best_chosen)
        chosen_sig = _assistant_signature(best_chosen["messages"])

        # Prioritize diverse badcase categories (hack -> invalid -> early_finish -> loop/fail).
        priority = {
            "hack_attempt": 0,
            "invalid_tool_call": 1,
            "early_finish": 2,
            "loop_or_failed_fix": 3,
        }
        rejs = sorted(
            rejected_pool[tid],
            key=lambda x: (priority[classify_badcase(x)], _trajectory_reward(x)),
        )

        seen_rej_sigs: Set[str] = set()
        seen_cats_this_task: Set[str] = set()
        kept_here = 0

        # Two-pass selection: first pick distinct badcase categories, then fill remaining quota.
        for distinct_only in (True, False):
            for rej in rejs:
                if kept_here >= max_pairs_per_task:
                    break
                rej_r = _trajectory_reward(rej)
                margin = chosen_r - rej_r
                if margin < min_reward_margin:
                    continue
                rej_sig = _assistant_signature(rej["messages"])
                if not rej_sig or rej_sig == chosen_sig or rej_sig in seen_rej_sigs:
                    continue
                cat = classify_badcase(rej)
                if distinct_only and cat in seen_cats_this_task:
                    continue

                seen_rej_sigs.add(rej_sig)
                seen_cats_this_task.add(cat)
                badcase_counts[cat] += 1
                chosen_source_counts[chosen_source] += 1
                margins.append(margin)
                pairs.append(
                    {
                        "task_id": tid,
                        "repo_name": str(rej.get("repo_name") or best_chosen.get("repo_name", "")),
                        "badcase_type": cat,
                        "chosen_source": chosen_source,
                        "chosen_turns": int(best_chosen.get("turns", 0)),
                        "rejected_turns": int(rej.get("turns", 0)),
                        "chosen_reward": round(chosen_r, 4),
                        "rejected_reward": round(rej_r, 4),
                        "reward_margin": round(margin, 4),
                        "chosen_messages": best_chosen["messages"],
                        "rejected_messages": rej["messages"],
                    }
                )
                kept_here += 1

    stats = {
        "total_dpo_pairs": len(pairs),
        "unique_tasks_covered": len({p["task_id"] for p in pairs}),
        "avg_reward_margin": round(sum(margins) / max(1, len(margins)), 4),
        "badcase_breakdown": dict(badcase_counts),
        "chosen_source_breakdown": dict(chosen_source_counts),
    }
    return pairs, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 DPO preference pairs from real SFT Badcases.")
    parser.add_argument("--sft-rollouts", required=True, help="JSONL of SFT rollouts (e.g. sft_rollout_k8.jsonl).")
    parser.add_argument("--fallback-chosen", default="", help="Optional Stage 1 sft_train.jsonl as fallback Chosen.")
    parser.add_argument("--min-reward-margin", type=float, default=0.2)
    parser.add_argument("--max-pairs-per-task", type=int, default=3)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    rollouts = load_jsonl(args.sft_rollouts)
    fallback = load_jsonl(args.fallback_chosen) if args.fallback_chosen else []
    pairs, stats = build_dpo_pairs(
        sft_rollouts=rollouts,
        fallback_chosen_traces=fallback,
        min_reward_margin=args.min_reward_margin,
        max_pairs_per_task=args.max_pairs_per_task,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = out_dir / "dpo_train.jsonl"
    with pairs_path.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    stats_path = out_dir / "dpo_data_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Stage 2 DPO Preference Data Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
