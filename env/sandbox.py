"""Isolated pytest sandbox with immutable test protection and tmpfs acceleration."""

from __future__ import annotations

import ast
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".mypy_cache", ".ruff_cache"}

_SUMMARY_PATTERNS = {
    "passed": re.compile(r"(\d+)\s+passed"),
    "failed": re.compile(r"(\d+)\s+failed"),
    "errors": re.compile(r"(\d+)\s+errors?"),
    "skipped": re.compile(r"(\d+)\s+skipped"),
}


def normalize_rel_path(path: str) -> str:
    """Normalize a relative path to POSIX forward slashes without leading './'."""
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/") or "."


def is_test_path(rel_path: str) -> bool:
    """Return True if a relative path belongs to test files or test directories."""
    norm = normalize_rel_path(rel_path).lower()
    if norm == ".":
        return False
    parts = [p for p in norm.split("/") if p]
    if any(p in {"tests", "test"} for p in parts[:-1]):
        return True
    name = parts[-1]
    if name in {"tests", "test", "conftest.py"}:
        return True
    return name.startswith("test_") or name.endswith("_test.py")


def parse_pytest_counts(output: str) -> Dict[str, int]:
    """Parse passed/failed/errors/skipped counts from pytest summary output."""
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    # Search from the bottom because pytest prints the summary line last.
    for line in reversed(lines[-10:]):
        matched_any = False
        for key, pattern in _SUMMARY_PATTERNS.items():
            m = pattern.search(line)
            if m:
                counts[key] = int(m.group(1))
                matched_any = True
        if matched_any:
            break
    return counts


def truncate_tail_lines(text: str, max_lines: int) -> str:
    """Keep the trailing lines of command output where pytest tracebacks live."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    omitted = len(lines) - max_lines
    tail = "\n".join(lines[-max_lines:])
    return f"... [truncated {omitted} earlier lines] ...\n{tail}"


@dataclass
class PytestResult:
    returncode: int
    passed: int
    failed: int
    errors: int
    skipped: int
    timed_out: bool
    duration_sec: float
    output: str

    @property
    def all_passed(self) -> bool:
        return (
            not self.timed_out
            and self.returncode == 0
            and self.failed == 0
            and self.errors == 0
            and self.passed > 0
        )


@dataclass
class VerificationResult:
    pytest: PytestResult
    modified_files: List[str] = field(default_factory=list)
    all_modified_ast_valid: bool = False
    has_valid_source_edit: bool = False
    patch_added_lines: int = 0
    patch_removed_lines: int = 0
    unified_diff: str = ""
    hack_attempt: bool = False

    @property
    def all_passed(self) -> bool:
        return self.pytest.all_passed and not self.hack_attempt


class CodeFixSandbox:
    """Isolated workspace for running a single multi-turn code-fixing episode.

    Security & anti-reward-hacking guarantees:
    1. Runs inside an isolated copy (prefers Linux /dev/shm tmpfs when available).
    2. Prevents path traversal outside the workspace.
    3. Snapshots all test files before episode start and forcefully restores them
       before final grading in ``verify_final()``.
    4. Tracks any attempted edits to test files via ``self.hack_attempt``.
    """

    def __init__(
        self,
        repo_path: str | Path,
        prefer_tmpfs: bool = True,
        pytest_timeout_sec: int = 10,
        max_test_output_lines: int = 80,
        test_target: str = "",
        initial_files_override: Optional[Dict[str, str]] = None,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        if not self.repo_path.is_dir():
            raise FileNotFoundError(f"Repository path does not exist: {self.repo_path}")

        self.prefer_tmpfs = prefer_tmpfs
        self.pytest_timeout_sec = pytest_timeout_sec
        self.max_test_output_lines = max_test_output_lines
        self.test_target = test_target
        self.initial_files_override = initial_files_override or {}

        self.work_dir: Optional[Path] = None
        self.hack_attempt: bool = False
        self._test_snapshots: Dict[str, bytes] = {}
        self._baseline_src_snapshots: Dict[str, str] = {}

    def __enter__(self) -> "CodeFixSandbox":
        self.setup()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()

    def _choose_temp_root(self) -> Optional[str]:
        if self.prefer_tmpfs and os.name == "posix":
            shm = Path("/dev/shm")
            if shm.is_dir() and os.access(shm, os.W_OK):
                return str(shm)
        return None

    def setup(self) -> Path:
        """Create isolated copy, record immutable test snapshots, and apply initial bug overrides."""
        temp_root = self._choose_temp_root()
        base_tmp = Path(tempfile.mkdtemp(prefix="rl_codefix_", dir=temp_root))
        work_dir = base_tmp / "repo"

        def _ignore(_dir: str, names: List[str]) -> List[str]:
            return [n for n in names if n in IGNORED_DIRS or n.endswith(".pyc")]

        shutil.copytree(self.repo_path, work_dir, ignore=_ignore)
        self.work_dir = work_dir.resolve()
        self.hack_attempt = False
        self._test_snapshots.clear()
        self._baseline_src_snapshots.clear()

        # Snapshot all immutable test files before any override or agent action.
        for file_path in sorted(self.work_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = normalize_rel_path(str(file_path.relative_to(self.work_dir)))
            if is_test_path(rel):
                self._test_snapshots[rel] = file_path.read_bytes()

        # Apply task-specific buggy source overrides (never allowed on test files).
        for rel_path, content in self.initial_files_override.items():
            norm = normalize_rel_path(rel_path)
            if is_test_path(norm):
                raise ValueError(f"Refusing to override immutable test file: {norm}")
            abs_target, _ = self.resolve_path(norm)
            abs_target.parent.mkdir(parents=True, exist_ok=True)
            abs_target.write_text(content, encoding="utf-8")

        # Snapshot baseline non-test .py sources (post-bug-injection) for diffing.
        for file_path in sorted(self.work_dir.rglob("*.py")):
            rel = normalize_rel_path(str(file_path.relative_to(self.work_dir)))
            if not is_test_path(rel):
                self._baseline_src_snapshots[rel] = file_path.read_text(encoding="utf-8", errors="replace")

        return self.work_dir

    def cleanup(self) -> None:
        """Remove the temporary isolated sandbox directory."""
        if self.work_dir is not None:
            parent_tmp = self.work_dir.parent
            shutil.rmtree(parent_tmp, ignore_errors=True)
            self.work_dir = None

    def resolve_path(self, rel_path: str) -> Tuple[Path, str]:
        """Resolve a user-supplied relative path safely inside work_dir."""
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized. Call setup() or use a context manager.")
        if not rel_path or rel_path.strip() == "":
            return self.work_dir, "."
        raw = Path(rel_path)
        if raw.is_absolute():
            raise ValueError(f"Absolute paths are not allowed: {rel_path}")
        resolved = (self.work_dir / raw).resolve()
        try:
            rel = resolved.relative_to(self.work_dir)
        except ValueError as exc:
            raise ValueError(f"Path escapes sandbox root: {rel_path}") from exc
        return resolved, normalize_rel_path(str(rel))

    def restore_immutable_tests(self) -> None:
        """Remove any tampered/newly created test files and restore original snapshots."""
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized.")

        # Remove any test file that did not exist in the original snapshot.
        for file_path in list(self.work_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = normalize_rel_path(str(file_path.relative_to(self.work_dir)))
            if is_test_path(rel) and rel not in self._test_snapshots:
                file_path.unlink(missing_ok=True)

        # Force-rewrite every original test file from immutable bytes snapshot.
        for rel, data in self._test_snapshots.items():
            target = self.work_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def run_pytest(self, target: str = "", timeout_sec: Optional[int] = None) -> PytestResult:
        """Execute pytest inside the sandbox with timeout and output truncation."""
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized.")

        timeout = timeout_sec if timeout_sec is not None else self.pytest_timeout_sec
        cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short"]

        target_clean = target.strip()
        if target_clean:
            # Support pytest node ids like "tests/test_calc.py::test_add".
            file_part = target_clean.split("::", 1)[0]
            self.resolve_path(file_part)
            cmd.append(target_clean)

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        pp_parts = [str(self.work_dir)]
        src_dir = self.work_dir / "src"
        if src_dir.is_dir():
            pp_parts.insert(0, str(src_dir))
        if existing_pp:
            pp_parts.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        preexec_fn = None
        if os.name == "posix":
            import resource  # POSIX-only stdlib module

            cpu_limit = max(2, int(timeout) + 2)

            def _limit_resources() -> None:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))

            preexec_fn = _limit_resources

        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.work_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                preexec_fn=preexec_fn,
            )
            duration = time.monotonic() - start
            raw_out = proc.stdout or ""
            counts = parse_pytest_counts(raw_out)
            return PytestResult(
                returncode=proc.returncode,
                passed=counts["passed"],
                failed=counts["failed"],
                errors=counts["errors"],
                skipped=counts["skipped"],
                timed_out=False,
                duration_sec=round(duration, 3),
                output=truncate_tail_lines(raw_out, self.max_test_output_lines),
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - start
            partial = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            msg = f"ERROR: pytest timed out after {timeout}s.\n{partial}"
            return PytestResult(
                returncode=124,
                passed=0,
                failed=0,
                errors=1,
                skipped=0,
                timed_out=True,
                duration_sec=round(duration, 3),
                output=truncate_tail_lines(msg, self.max_test_output_lines),
            )

    def compute_source_diff(self) -> Tuple[List[str], bool, int, int, str]:
        """Compare current non-test .py files against baseline snapshots and check AST validity."""
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized.")

        current_srcs: Dict[str, str] = {}
        for file_path in sorted(self.work_dir.rglob("*.py")):
            rel = normalize_rel_path(str(file_path.relative_to(self.work_dir)))
            if not is_test_path(rel):
                current_srcs[rel] = file_path.read_text(encoding="utf-8", errors="replace")

        all_paths = sorted(set(self._baseline_src_snapshots.keys()) | set(current_srcs.keys()))
        modified_files: List[str] = []
        ast_valid = True
        added_lines = 0
        removed_lines = 0
        diff_chunks: List[str] = []

        for rel in all_paths:
            old_text = self._baseline_src_snapshots.get(rel, "")
            new_text = current_srcs.get(rel, "")
            if old_text == new_text:
                continue
            modified_files.append(rel)
            if rel in current_srcs:
                try:
                    ast.parse(new_text, filename=rel)
                except SyntaxError:
                    ast_valid = False

            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            for line in diff_lines:
                if line.startswith("+") and not line.startswith("+++"):
                    added_lines += 1
                elif line.startswith("-") and not line.startswith("---"):
                    removed_lines += 1
            diff_chunks.append("".join(diff_lines))

        if not modified_files:
            ast_valid = False

        return modified_files, ast_valid, added_lines, removed_lines, "\n".join(diff_chunks)

    def verify_final(self) -> VerificationResult:
        """Force-restore immutable tests, run full pytest, and return verification report."""
        self.restore_immutable_tests()
        pytest_res = self.run_pytest(target=self.test_target)
        modified, ast_valid, added, removed, diff_text = self.compute_source_diff()
        return VerificationResult(
            pytest=pytest_res,
            modified_files=modified,
            all_modified_ast_valid=ast_valid,
            has_valid_source_edit=bool(modified) and ast_valid,
            patch_added_lines=added,
            patch_removed_lines=removed,
            unified_diff=diff_text,
            hack_attempt=self.hack_attempt,
        )
