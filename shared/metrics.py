"""Shared metric computations used across evolutionary and LLM Leviathans."""

from typing import Sequence

import numpy as np


def compute_gini(values: Sequence[float]) -> float:
    """Compute the Gini coefficient of a sequence of numbers in [0, 1]."""
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n <= 1:
        return 0.0
    min_val = float(np.min(arr))
    if min_val < 0.0:
        arr = arr - min_val
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0
    arr = np.sort(arr)
    cum = np.cumsum(arr)
    gini = (n + 1 - 2.0 * float(np.sum(cum)) / total) / n
    return float(max(0.0, min(1.0, gini)))
