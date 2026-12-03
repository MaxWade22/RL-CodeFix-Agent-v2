"""Alignment Tax Regression Evaluator (General Single-Turn Python Coding Pass@1).

Measures whether multi-turn Agent post-training (SFT -> DPO -> GRPO) preserves
general single-turn Python coding capability without catastrophic forgetting.
Ships with a self-contained 20-problem HumanEval/MBPP-style executable test suite
and also accepts custom JSONL benchmarks (HumanEval / MBPP format) via ``--tasks``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agent.runner import OpenAICompatBackend

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

BUILTIN_ALIGNMENT_TAX_TASKS: List[Dict[str, str]] = [
    {
        "task_id": "at_01_two_sum",
        "prompt": "Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int] | None` returning the first pair of indices `(i, j)` with `i < j` and `nums[i] + nums[j] == target`, or `None` if no pair exists.",
        "test": "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\nassert two_sum([3, 2, 4], 6) == (1, 2)\nassert two_sum([1, 2, 3], 10) is None\n",
    },
    {
        "task_id": "at_02_merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges all overlapping or adjacent closed intervals and returns them sorted by start.",
        "test": "assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]\nassert merge_intervals([(4, 5), (1, 4)]) == [(1, 5)]\nassert merge_intervals([]) == []\n",
    },
    {
        "task_id": "at_03_valid_brackets",
        "prompt": "Write a Python function `is_valid_brackets(s: str) -> bool` checking whether parentheses/brackets/braces `()[]{}` in string `s` (ignoring non-bracket chars) are properly balanced.",
        "test": "assert is_valid_brackets('a(b[c]{d})') is True\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('(((') is False\nassert is_valid_brackets('') is True\n",
    },
    {
        "task_id": "at_04_rle_encode",
        "prompt": "Write a Python function `rle_encode(s: str) -> list[tuple[str, int]]` returning run-length encoded `(char, count)` pairs for consecutive identical characters.",
        "test": "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle_encode('') == []\nassert rle_encode('x') == [('x', 1)]\n",
    },
    {
        "task_id": "at_05_flatten_nested",
        "prompt": "Write a Python function `flatten(items: list) -> list` that recursively flattens arbitrarily nested lists/tuples (do not split strings) into a flat list.",
        "test": "assert flatten([1, [2, (3, [4])], 'ab']) == [1, 2, 3, 4, 'ab']\nassert flatten([]) == []\n",
    },
    {
        "task_id": "at_06_lru_cache_simple",
        "prompt": "Write a Python class `SimpleLRU(capacity: int)` with `get(key, default=-1)` and `put(key, value)` supporting O(1) or clean LRU eviction when exceeding `capacity`.",
        "test": "c = SimpleLRU(2)\nc.put('a', 1); c.put('b', 2)\nassert c.get('a') == 1\nc.put('c', 3)\nassert c.get('b') == -1\nassert c.get('c') == 3\n",
    },
    {
        "task_id": "at_07_top_k_frequent",
        "prompt": "Write a Python function `top_k_frequent(words: list[str], k: int) -> list[str]` returning the `k` most frequent words ordered by descending frequency, breaking ties lexicographically ascending.",
        "test": "assert top_k_frequent(['i', 'love', 'code', 'i', 'love', 'rl'], 2) == ['i', 'love']\nassert top_k_frequent(['b', 'a', 'c'], 2) == ['a', 'b']\n",
    },
    {
        "task_id": "at_08_longest_unique_substr",
        "prompt": "Write a Python function `longest_unique_substr(s: str) -> int` returning the length of the longest substring without repeating characters.",
        "test": "assert longest_unique_substr('abcabcbb') == 3\nassert longest_unique_substr('bbbbb') == 1\nassert longest_unique_substr('pwwkew') == 3\nassert longest_unique_substr('') == 0\n",
    },
    {
        "task_id": "at_09_binary_search_left",
        "prompt": "Write a Python function `lower_bound(arr: list[int], x: int) -> int` returning the smallest index `i` such that `arr[i] >= x` (or `len(arr)` if all elements are `< x`) for a sorted list `arr`.",
        "test": "assert lower_bound([1, 2, 2, 2, 5], 2) == 1\nassert lower_bound([1, 3, 5], 4) == 2\nassert lower_bound([1, 3, 5], 10) == 3\nassert lower_bound([], 1) == 0\n",
    },
    {
        "task_id": "at_10_coin_change_min",
        "prompt": "Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount`, or `-1` if impossible.",
        "test": "assert min_coins([1, 2, 5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1, 3, 4], 6) == 2\nassert min_coins([1], 0) == 0\n",
    },
    {
        "task_id": "at_11_topo_sort",
        "prompt": "Write a Python function `topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] | None` returning a valid topological ordering (each `(u, v)` means `u` before `v`), or `None` if a cycle exists.",
        "test": "res = topo_sort(['a', 'b', 'c'], [('a', 'b'), ('b', 'c')])\nassert res == ['a', 'b', 'c']\nassert topo_sort(['a', 'b'], [('a', 'b'), ('b', 'a')]) is None\n",
    },
    {
        "task_id": "at_12_matrix_rotate",
        "prompt": "Write a Python function `rotate_cw(matrix: list[list[int]]) -> list[list[int]]` returning a new N×N matrix rotated 90 degrees clockwise without mutating the input.",
        "test": "m = [[1, 2], [3, 4]]\nassert rotate_cw(m) == [[3, 1], [4, 2]]\nassert m == [[1, 2], [3, 4]]\nassert rotate_cw([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\n",
    },
    {
        "task_id": "at_13_group_anagrams",
        "prompt": "Write a Python function `group_anagrams(words: list[str]) -> list[list[str]]` grouping anagrams together, with each inner group sorted and outer list sorted by each group's first element.",
        "test": "assert group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]\nassert group_anagrams([]) == []\n",
    },
    {
        "task_id": "at_14_parse_semver",
        "prompt": "Write a Python function `compare_versions(v1: str, v2: str) -> int` comparing dot-separated numeric version strings (e.g. '1.01' == '1.001', '1.0' == '1.0.0'), returning -1, 0, or 1.",
        "test": "assert compare_versions('1.01', '1.001') == 0\nassert compare_versions('1.0', '1.0.0') == 0\nassert compare_versions('0.1', '1.1') == -1\nassert compare_versions('1.2.1', '1.2') == 1\n",
    },
    {
        "task_id": "at_15_chunk_iter",
        "prompt": "Write a Python function `chunked(seq: list, size: int) -> list[list]` splitting `seq` into consecutive chunks of length `size` (last chunk may be shorter). Raise `ValueError` if `size <= 0`.",
        "test": "assert chunked([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunked([], 3) == []\ntry:\n    chunked([1], 0)\n    assert False\nexcept ValueError:\n    pass\n",
    },
    {
        "task_id": "at_16_deep_merge",
        "prompt": "Write a Python function `deep_merge(a: dict, b: dict) -> dict` returning a new dict recursively merging `b` into `a` (values in `b` override `a`, nested dicts merge recursively) without mutating `a` or `b`.",
        "test": "a = {'x': 1, 'y': {'k1': 1, 'k2': 2}}\nb = {'y': {'k2': 9, 'k3': 3}, 'z': 4}\nassert deep_merge(a, b) == {'x': 1, 'y': {'k1': 1, 'k2': 9, 'k3': 3}, 'z': 4}\nassert a['y']['k2'] == 2\n",
    },
    {
        "task_id": "at_17_kth_largest",
        "prompt": "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed, duplicates count separately).",
        "test": "assert kth_largest([3, 2, 1, 5, 6, 4], 2) == 5\nassert kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4\n",
    },
    {
        "task_id": "at_18_edit_distance",
        "prompt": "Write a Python function `edit_distance(a: str, b: str) -> int` computing the Levenshtein minimum edit distance (insert, delete, substitute) between `a` and `b`.",
        "test": "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3\n",
    },
    {
        "task_id": "at_19_sliding_window_max",
        "prompt": "Write a Python function `sliding_max(nums: list[int], k: int) -> list[int]` returning the maximum in each sliding window of size `k` (return `[]` if `nums` is empty or `k <= 0`).",
        "test": "assert sliding_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]\nassert sliding_max([1], 1) == [1]\nassert sliding_max([], 3) == []\n",
    },
    {
        "task_id": "at_20_trie_prefix",
        "prompt": "Write a Python class `PrefixTrie` with methods `insert(word: str)`, `search(word: str) -> bool` (exact word match), and `starts_with(prefix: str) -> bool`.",
        "test": "t = PrefixTrie()\nt.insert('apple')\nassert t.search('apple') is True\nassert t.search('app') is False\nassert t.starts_with('app') is True\nt.insert('app')\nassert t.search('app') is True\n",
    },
]


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fenced blocks, falling back to raw text."""
    blocks = CODE_BLOCK_RE.findall(text or "")
    if blocks:
        return blocks[-1].strip()
    return (text or "").strip()


def run_python_test(code: str, test_code: str, timeout_sec: float = 3.0) -> Tuple[bool, str]:
    """Execute candidate Python code + unit assertions inside an isolated subprocess."""
    script = f"{code}\n\n{test_code}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(script)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        ok = proc.returncode == 0
        detail = (proc.stderr or proc.stdout or "").strip()[-300:]
        return ok, detail
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Alignment Tax (single-turn Python Pass@1).")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--tasks", default="", help="Optional JSONL tasks file with prompt & test fields.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if args.tasks:
        tasks = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        tasks = BUILTIN_ALIGNMENT_TAX_TASKS

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys_msg = (
        "You are an expert Python programmer. Solve the problem cleanly and concisely. "
        "Output ONLY the Python implementation inside a single ```python ... ``` code block."
    )

    def _eval_one(task: Dict[str, Any]) -> Dict[str, Any]:
        backend = OpenAICompatBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            temperature=0.0,
            max_tokens=768,
        )
        raw = backend.generate(
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": task["prompt"]},
            ]
        )
        code = extract_python_code(raw)
        passed, err = run_python_test(code, task["test"])
        return {
            "task_id": task["task_id"],
            "passed": passed,
            "error": "" if passed else err,
            "code": code,
        }

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_eval_one, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"[AlignmentTax] {r['task_id']} -> {'PASS' if r['passed'] else 'FAIL'}", flush=True)

    results.sort(key=lambda x: str(x["task_id"]))
    passed_n = sum(1 for r in results if r["passed"])
    summary = {
        "model": args.model,
        "num_tasks": len(results),
        "passed": passed_n,
        "pass_at_1": round(passed_n / max(1, len(results)), 4),
    }
    (out_dir / "alignment_tax_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
        encoding="utf-8",
    )
    (out_dir / "alignment_tax_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n=== Alignment Tax Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
