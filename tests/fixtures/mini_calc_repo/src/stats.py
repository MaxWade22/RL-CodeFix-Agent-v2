"""Summary statistics helpers over sequences."""

from __future__ import annotations

from typing import List, Sequence

from src.math_utils import safe_divide


def trimmed_slice(values: Sequence[float], keep_count: int) -> List[float]:
    """Return the first keep_count items after sorting ascending."""
    if not values or keep_count <= 0:
        return []
    ordered = sorted(values)
    return ordered[:keep_count]


def mean(values: Sequence[float]) -> float:
    """Compute arithmetic mean; raise ValueError on empty input."""
    if not values:
        raise ValueError("values must not be empty")
    return safe_divide(float(sum(values)), float(len(values)))


def second_largest(values: Sequence[float]) -> float:
    """Return the second largest item from a sequence of length >= 2."""
    if len(values) < 2:
        raise ValueError("need at least two values")
    ordered = sorted(values)
    return ordered[-2]
