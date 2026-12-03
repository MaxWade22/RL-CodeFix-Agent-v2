"""AST-based controllable Python bug injector with double pytest verification.

Generates surgical single-file multi-family bugs (boundary comparison, logic flip,
index offset, control-flow drop, guard removal, call argument swap) while preserving
original formatting and comments, then verifies each candidate against pytest.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from env.sandbox import CodeFixSandbox, IGNORED_DIRS, is_test_path, normalize_rel_path

_FAILED_NODE_RE = re.compile(r"^FAILED\s+(\S+)", re.MULTILINE)


@dataclass
class MutationCandidate:
    rel_path: str
    bug_type: str
    lineno: int
    mutated_source: str
    original_source: str
    diff_lines: int
    unified_diff: str


def _compute_line_offsets(source: str) -> List[int]:
    """Return 0-based character start offset for each 1-based line number."""
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _node_span(source: str, line_offsets: Sequence[int], node: ast.AST) -> Optional[Tuple[int, int]]:
    """Compute exact (start_char, end_char) span for an AST node."""
    lineno = getattr(node, "lineno", None)
    col_offset = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col_offset = getattr(node, "end_col_offset", None)
    if None in (lineno, col_offset, end_lineno, end_col_offset):
        return None
    # Note: AST col_offset is UTF-8 byte offset within the line; convert safely to str index.
    start_line_text = source.splitlines(keepends=True)[lineno - 1]
    end_line_text = source.splitlines(keepends=True)[end_lineno - 1]
    start_col_char = len(start_line_text.encode("utf-8")[:col_offset].decode("utf-8"))
    end_col_char = len(end_line_text.encode("utf-8")[:end_col_offset].decode("utf-8"))
    return line_offsets[lineno - 1] + start_col_char, line_offsets[end_lineno - 1] + end_col_char


def _build_candidate(
    rel_path: str,
    bug_type: str,
    lineno: int,
    original_source: str,
    mutated_source: str,
    max_patch_lines: int,
) -> Optional[MutationCandidate]:
    if mutated_source == original_source:
        return None
    try:
        ast.parse(mutated_source, filename=rel_path)
    except SyntaxError:
        return None

    diff_iter = list(
        difflib.unified_diff(
            original_source.splitlines(keepends=True),
            mutated_source.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
        )
    )
    changed = sum(
        1
        for line in diff_iter
        if (line.startswith("+") and not line.startswith("+++"))
        or (line.startswith("-") and not line.startswith("---"))
    )
    if changed == 0 or changed > max_patch_lines:
        return None
    return MutationCandidate(
        rel_path=rel_path,
        bug_type=bug_type,
        lineno=lineno,
        mutated_source=mutated_source,
        original_source=original_source,
        diff_lines=changed,
        unified_diff="".join(diff_iter),
    )


def _is_guard_condition(test: ast.AST) -> bool:
    """Detect common guard checks like `if not x:`, `if x is None:`, `if len(x) == 0:`."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return True
    if isinstance(test, ast.Compare):
        if any(isinstance(op, (ast.Is, ast.IsNot)) for op in test.ops):
            return True
        if isinstance(test.left, ast.Call) and isinstance(test.left.func, ast.Name) and test.left.func.id == "len":
            return True
    return False


_CMP_SWAPS = {
    ast.Lt: "<=",
    ast.LtE: "<",
    ast.Gt: ">=",
    ast.GtE: ">",
    ast.Eq: "!=",
    ast.NotEq: "==",
}


def generate_file_mutations(rel_path: str, source: str, max_patch_lines: int = 20) -> List[MutationCandidate]:
    """Generate surgical AST mutation candidates across 6 semantic bug families for one file."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return []

    line_offsets = _compute_line_offsets(source)
    candidates: List[MutationCandidate] = []
    seen_sources = set()

    def _add(bug_type: str, node: ast.AST, replacement: str) -> None:
        span = _node_span(source, line_offsets, node)
        if span is None:
            return
        start, end = span
        mutated = source[:start] + replacement + source[end:]
        if mutated in seen_sources:
            return
        cand = _build_candidate(rel_path, bug_type, getattr(node, "lineno", 1), source, mutated, max_patch_lines)
        if cand is not None:
            seen_sources.add(mutated)
            candidates.append(cand)

    for node in ast.walk(tree):
        # 1. boundary_cmp: swap < <-> <=, > <-> >=, == <-> !=
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            op_type = type(node.ops[0])
            if op_type in _CMP_SWAPS:
                left_src = ast.unparse(node.left)
                right_src = ast.unparse(node.comparators[0])
                _add("boundary_cmp", node, f"{left_src} {_CMP_SWAPS[op_type]} {right_src}")

        # 2. logic_flip: swap `and` <-> `or`, or remove `not`
        elif isinstance(node, ast.BoolOp):
            new_op = " or " if isinstance(node.op, ast.And) else " and "
            joined = new_op.join(ast.unparse(v) for v in node.values)
            _add("logic_flip", node, f"({joined})")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            _add("logic_flip", node, ast.unparse(node.operand))

        # 3. index_offset: shift numeric index or slice upper bound by 1
        elif isinstance(node, ast.Subscript):
            slc = node.slice
            if isinstance(slc, ast.Constant) and isinstance(slc.value, int) and not isinstance(slc.value, bool):
                shifted = slc.value - 1 if slc.value > 0 else slc.value + 1
                _add("index_offset", slc, str(shifted))
            elif isinstance(slc, ast.Slice) and slc.upper is not None:
                upper_src = ast.unparse(slc.upper)
                _add("index_offset", slc.upper, f"({upper_src}) - 1")

        # 4 & 5. guard_removal / control_flow_drop on `if` statements
        elif isinstance(node, ast.If):
            if _is_guard_condition(node.test):
                _add("guard_removal", node.test, "False")
            else:
                _add("control_flow_drop", node.test, f"not ({ast.unparse(node.test)})")

        # 6. call_arg_swap: swap first two distinct positional arguments
        elif isinstance(node, ast.Call) and len(node.args) >= 2 and not node.keywords:
            a0 = ast.unparse(node.args[0])
            a1 = ast.unparse(node.args[1])
            if a0 != a1:
                rest = [ast.unparse(a) for a in node.args[2:]]
                swapped_args = ", ".join([a1, a0, *rest])
                func_src = ast.unparse(node.func)
                _add("call_arg_swap", node, f"{func_src}({swapped_args})")

    return candidates


def extract_failing_tests(pytest_output: str) -> List[str]:
    """Extract failing pytest node IDs from `pytest -q` output."""
    return sorted(set(_FAILED_NODE_RE.findall(pytest_output)))


def sanitize_symptom(pytest_output: str, target_file: str) -> str:
    """Create a realistic bug symptom summary without leaking exact mutated file paths."""
    lines = []
    target_basename = Path(target_file).name
    for line in pytest_output.splitlines():
        if target_file in line or target_basename in line:
            continue
        lines.append(line)
    cleaned = "\n".join(lines[-25:]).strip()
    return cleaned or "One or more unit tests fail with unexpected output or exceptions."


def inject_verified_bugs(
    repo_path: str | Path,
    repo_name: str,
    split: str = "train",
    max_bugs: int = 30,
    max_failed_tests: int = 15,
    max_patch_lines: int = 20,
    pytest_timeout_sec: int = 10,
    test_target: str = "",
    source_filter: str = "",
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Generate and double-verify AST-injected bug tasks for a Python repository."""
    repo_dir = Path(repo_path).resolve()

    # Step 1: Confirm clean baseline passes 100%.
    with CodeFixSandbox(repo_dir, pytest_timeout_sec=pytest_timeout_sec, test_target=test_target) as clean_sb:
        baseline = clean_sb.run_pytest(target=test_target)
        if not baseline.all_passed:
            raise RuntimeError(
                f"Clean repository '{repo_name}' failed baseline pytest "
                f"(passed={baseline.passed}, failed={baseline.failed}, errors={baseline.errors})."
            )

    # Step 2: Enumerate candidate mutations across non-test .py files.
    all_candidates: List[MutationCandidate] = []
    for py_file in sorted(repo_dir.rglob("*.py")):
        if any(part in IGNORED_DIRS for part in py_file.parts):
            continue
        rel = normalize_rel_path(str(py_file.relative_to(repo_dir)))
        if is_test_path(rel):
            continue
        if source_filter and source_filter not in rel:
            continue
        src = py_file.read_text(encoding="utf-8", errors="replace")
        all_candidates.extend(generate_file_mutations(rel, src, max_patch_lines=max_patch_lines))

    rng = random.Random(seed)
    rng.shuffle(all_candidates)

    tasks: List[Dict[str, object]] = []
    max_attempts = max(max_bugs * 6, 60)
    for idx, cand in enumerate(all_candidates[:max_attempts]):
        if len(tasks) >= max_bugs:
            break

        with CodeFixSandbox(
            repo_dir,
            pytest_timeout_sec=pytest_timeout_sec,
            test_target=test_target,
            initial_files_override={cand.rel_path: cand.mutated_source},
        ) as mutated_sb:
            res = mutated_sb.run_pytest(target=test_target)
            if res.timed_out or res.errors > 0 or res.failed < 1 or res.failed > max_failed_tests:
                continue

            # Compute reverse patch (buggy -> clean) as gold reference patch.
            gold_patch = "".join(
                difflib.unified_diff(
                    cand.mutated_source.splitlines(keepends=True),
                    cand.original_source.splitlines(keepends=True),
                    fromfile=f"a/{cand.rel_path}",
                    tofile=f"b/{cand.rel_path}",
                    n=2,
                )
            )
            failing_tests = extract_failing_tests(res.output)
            task_id = f"{repo_name}__{cand.bug_type}__{len(tasks) + 1:03d}"
            tasks.append(
                {
                    "task_id": task_id,
                    "repo_name": repo_name,
                    "split": split,
                    "bug_type": cand.bug_type,
                    "target_file": cand.rel_path,
                    "target_lineno": cand.lineno,
                    "test_target": test_target,
                    "buggy_files": {cand.rel_path: cand.mutated_source},
                    "gold_files": {cand.rel_path: cand.original_source},
                    "gold_patch": gold_patch,
                    "failing_tests": failing_tests,
                    "initial_failed_count": res.failed,
                    "initial_passed_count": res.passed,
                    "baseline_pytest_sec": baseline.duration_sec,
                    "symptom": sanitize_symptom(res.output, cand.rel_path),
                }
            )

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AST-injected verified Python bug-fixing tasks.")
    parser.add_argument("--repo", required=True, help="Path to clean local Python repository.")
    parser.add_argument("--repo-name", required=True, help="Logical repository name.")
    parser.add_argument("--split", default="train", choices=["smoke", "train", "val", "test"])
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--max-bugs", type=int, default=20)
    parser.add_argument("--max-failed-tests", type=int, default=15)
    parser.add_argument("--max-patch-lines", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tasks = inject_verified_bugs(
        repo_path=args.repo,
        repo_name=args.repo_name,
        split=args.split,
        max_bugs=args.max_bugs,
        max_failed_tests=args.max_failed_tests,
        max_patch_lines=args.max_patch_lines,
        pytest_timeout_sec=args.timeout,
        seed=args.seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")
    print(f"Generated {len(tasks)} verified tasks -> {out_path}")


if __name__ == "__main__":
    main()
