"""Clone curated pure-Python repos and build repo-level split AST-injected task JSONLs."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, List

from data_pipeline.ast_bug_injector import inject_verified_bugs


def clone_repo(url: str, dest: Path) -> bool:
    if dest.exists() and any(dest.iterdir()):
        print(f"[SKIP] Repo already exists: {dest}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[CLONE] {url} -> {dest}")
    proc = subprocess.run(
        ["git", "clone", "--depth", "1", url, str(dest)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        print(f"[WARN] Failed to clone {url}: {proc.stdout[-300:]}")
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare curated repos and generate split CodeFix JSONL datasets.")
    parser.add_argument("--registry", default="data_pipeline/repo_registry.json")
    parser.add_argument("--repos-root", required=True, help="Directory under /data to store cloned repos.")
    parser.add_argument("--output-dir", required=True, help="Directory under /data to write split JSONLs.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--only-repos", nargs="*", default=[], help="Optional whitelist of repo names to process.")
    parser.add_argument("--output-prefix", default="", help="Optional prefix for output JSONL filenames.")
    parser.add_argument("--max-bugs-per-repo", type=int, default=25)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    registry = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    repos_root = Path(args.repos_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    only_repos = set(args.only_repos or [])
    tasks_by_split: Dict[str, List[dict]] = {s: [] for s in args.splits}
    summary: List[dict] = []

    for entry in registry.get("repos", []):
        split = entry["split"]
        if split not in tasks_by_split:
            continue
        name = entry["name"]
        if only_repos and name not in only_repos:
            continue
        source = entry["source"]
        if source.startswith("local:"):
            repo_dir = Path(source.split("local:", 1)[1]).resolve()
        else:
            repo_dir = repos_root / name
            if not clone_repo(source, repo_dir):
                summary.append({"repo": name, "split": split, "status": "clone_failed", "tasks": 0})
                continue

        test_target = str(entry.get("test_target", "") or "")
        source_filter = str(entry.get("source_filter", "") or "")
        try:
            tasks = inject_verified_bugs(
                repo_path=repo_dir,
                repo_name=name,
                split=split,
                max_bugs=args.max_bugs_per_repo,
                pytest_timeout_sec=args.timeout,
                test_target=test_target,
                source_filter=source_filter,
                seed=args.seed,
            )
            tasks_by_split[split].extend(tasks)
            baseline_sec = tasks[0]["baseline_pytest_sec"] if tasks else None
            summary.append(
                {
                    "repo": name,
                    "split": split,
                    "status": "ok",
                    "tasks": len(tasks),
                    "baseline_pytest_sec": baseline_sec,
                }
            )
            print(f"[OK] {name} ({split}): {len(tasks)} verified tasks (pytest={baseline_sec}s)", flush=True)
        except Exception as exc:
            summary.append({"repo": name, "split": split, "status": f"error: {exc}", "tasks": 0})
            print(f"[WARN] {name} ({split}) skipped: {exc}", flush=True)

    prefix = args.output_prefix or ""
    for split, items in tasks_by_split.items():
        out_path = output_dir / f"{prefix}{split}_tasks.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[SAVED] {split}: {len(items)} tasks -> {out_path}")

    (output_dir / f"{prefix}dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
