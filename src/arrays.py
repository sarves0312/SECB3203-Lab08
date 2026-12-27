"""Week 9 - NumPy for a genes x samples count matrix."""

import numpy as np


def cpm(counts: np.ndarray) -> np.ndarray:
    """Counts per million, computed per sample (column)."""
    arr = np.asarray(counts, dtype=float)
    if arr.ndim != 2:
        raise ValueError("counts must be a 2D array (genes x samples)")

    totals = arr.sum(axis=0)
    if np.any(totals == 0):
        raise ValueError("counts contains a sample with zero total counts")

    return (arr / totals) * 1_000_000.0


def log2p(x: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    """log2(x + pseudocount); the pseudocount avoids log2(0)."""
    if not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError("pseudocount must be a positive finite number")

    arr = np.asarray(x, dtype=float)
    if np.any(arr < 0):
        raise ValueError("x must not contain negative values")

    return np.log2(arr + pseudocount)


def zscore_rows(x: np.ndarray) -> np.ndarray:
    """Standardise each row (gene) to mean 0 and standard deviation 1.

    Uses the population standard deviation. Rows with zero variance become 0.0.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError("x must be a 2D array (genes x samples)")

    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, ddof=0, keepdims=True)
    out = np.zeros_like(arr, dtype=float)

    return np.divide(arr - mean, std, out=out, where=std > 0)


def top_variable(x: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n rows with the highest variance, most variable first."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError("x must be a 2D array (genes x samples)")

    n_int = int(n)
    if n_int < 0:
        raise ValueError("n must be non-negative")

    variances = arr.var(axis=1, ddof=0)
    order = np.argsort(-variances, kind="stable")
    return order[:n_int].astype(int)