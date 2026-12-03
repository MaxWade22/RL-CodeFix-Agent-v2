"""Unit tests for mini_calc_repo."""

import pytest

from src.math_utils import clamp, is_in_open_range, safe_divide
from src.pipeline import normalized_trimmed_mean
from src.stats import mean, second_largest, trimmed_slice


def test_clamp_boundaries():
    assert clamp(5.0, 0.0, 10.0) == 5.0
    assert clamp(-2.0, 0.0, 10.0) == 0.0
    assert clamp(15.0, 0.0, 10.0) == 10.0
    assert clamp(0.0, 0.0, 10.0) == 0.0
    assert clamp(10.0, 0.0, 10.0) == 10.0


def test_clamp_invalid_bounds():
    with pytest.raises(ValueError):
        clamp(5.0, 10.0, 2.0)


def test_safe_divide():
    assert safe_divide(10.0, 2.0) == 5.0
    assert safe_divide(3.0, 6.0) == 0.5
    with pytest.raises(ZeroDivisionError):
        safe_divide(1.0, 0.0)


def test_open_range():
    assert is_in_open_range(5, 1, 10) is True
    assert is_in_open_range(1, 1, 10) is False
    assert is_in_open_range(10, 1, 10) is False
    assert is_in_open_range(0, 1, 10) is False


def test_trimmed_slice():
    assert trimmed_slice([9, 1, 5, 3], 2) == [1, 3]
    assert trimmed_slice([], 3) == []
    assert trimmed_slice([1, 2], 0) == []


def test_mean():
    assert mean([2.0, 4.0, 6.0]) == 4.0
    with pytest.raises(ValueError):
        mean([])


def test_second_largest():
    assert second_largest([10, 2, 8, 4]) == 8
    with pytest.raises(ValueError):
        second_largest([5])


def test_normalized_trimmed_mean():
    assert normalized_trimmed_mean([10.0, 20.0, 100.0], keep_count=2, scale=30.0) == pytest.approx(0.5)
    assert normalized_trimmed_mean([50.0, 60.0], keep_count=2, scale=10.0) == 1.0
    assert normalized_trimmed_mean([], keep_count=2, scale=10.0) == 0.0
