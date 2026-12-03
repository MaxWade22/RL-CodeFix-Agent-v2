"""Core numeric helpers with boundary, guard, and argument-order logic."""

from __future__ import annotations


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value into the closed interval [low, high]."""
    if low > high:
        raise ValueError("low must be <= high")
    if value < low:
        return low
    if value > high:
        return high
    return value


def safe_divide(numerator: float, denominator: float) -> float:
    """Divide numerator by denominator, rejecting zero denominators."""
    if denominator == 0:
        raise ZeroDivisionError("denominator cannot be zero")
    return numerator / denominator


def is_in_open_range(value: int, start: int, end: int) -> bool:
    """Return True iff start < value < end."""
    return value > start and value < end
