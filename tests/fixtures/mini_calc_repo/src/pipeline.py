"""Cross-module pipeline combining math_utils and stats."""

from __future__ import annotations

from typing import Sequence

from src.math_utils import clamp, safe_divide
from src.stats import mean, trimmed_slice


def normalized_trimmed_mean(values: Sequence[float], keep_count: int, scale: float) -> float:
    """Compute trimmed mean divided by scale, clamped to [0.0, 1.0]."""
    subset = trimmed_slice(values, keep_count)
    if not subset:
        return 0.0
    avg = mean(subset)
    ratio = safe_divide(avg, scale)
    return clamp(ratio, 0.0, 1.0)
