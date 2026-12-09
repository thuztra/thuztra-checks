# SPDX-License-Identifier: Apache-2.0
"""Input validation shared by all checks. Bad input raises ValueError."""

from __future__ import annotations

import numpy as np


class InputError(ValueError):
    """Raised when input cannot give a meaningful check result."""


def _require_finite_squares(arr: np.ndarray, what: str) -> None:
    """Raise if the sum of squares overflows to inf.

    Values near 1e308 are finite on their own, but means and variances of
    them overflow and turn into NaN or inf, and a NaN statistic once made the
    luck check and PBO pass. Rejecting here keeps every check that reads a
    series or a matrix from doing arithmetic on such input.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        total = float(np.sum(np.square(arr)))
    if not np.isfinite(total):
        raise InputError(f"{what} has values too large to compute with")


# Fewest observations a check will run on. This is a library choice, not a
# value from any of the cited papers: the PSR/DSR/MinTRL formulas are
# asymptotic and use sample skewness and kurtosis, and with a handful of
# points they can report near-certainty (3 points gave PSR 0.99995).
MIN_OBSERVATIONS = 30


def as_returns(x, min_len: int = 3, what: str = "returns") -> np.ndarray:
    """Return a 1-D float array, or raise InputError.

    Rejects: non-numeric data, NaN or inf, fewer than ``min_len`` values.
    """
    try:
        arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} must be numeric") from exc
    if arr.ndim != 1:
        arr = np.squeeze(arr)
        if arr.ndim != 1:
            raise InputError(f"{what} must be one-dimensional")
    if arr.size < min_len:
        raise InputError(f"{what} needs at least {min_len} values, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise InputError(f"{what} contains NaN or infinite values")
    _require_finite_squares(arr, what)
    return arr


def require_variation(arr: np.ndarray, what: str = "returns") -> None:
    """Raise if the series (or any column) is exactly constant.

    Uses the range, not the standard deviation: np.std of a constant float
    series can come out as a tiny positive number through rounding, which
    would give an absurd Sharpe ratio instead of an error.
    """
    rng = np.ptp(arr, axis=0)
    if np.any(rng == 0.0):
        raise InputError(f"{what} have zero variance (constant values)")


def as_matrix(x, min_rows: int = 4, min_cols: int = 2,
              what: str = "trial matrix") -> np.ndarray:
    """Return a 2-D float array (rows = time, columns = trials), or raise."""
    try:
        arr = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} must be numeric") from exc
    if arr.ndim != 2:
        raise InputError(f"{what} must be two-dimensional (time x trials)")
    t, n = arr.shape
    if t < min_rows:
        raise InputError(f"{what} needs at least {min_rows} rows, got {t}")
    if n < min_cols:
        raise InputError(f"{what} needs at least {min_cols} columns, got {n}")
    if not np.all(np.isfinite(arr)):
        raise InputError(f"{what} contains NaN or infinite values")
    _require_finite_squares(arr, what)
    return arr


def positive_int(v, what: str, minimum: int = 1) -> int:
    if isinstance(v, bool):
        raise InputError(f"{what} must be an integer")
    try:
        iv = int(v)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{what} must be an integer") from exc
    if iv != v or iv < minimum:
        raise InputError(f"{what} must be an integer >= {minimum}")
    return iv


def finite_float(v, what: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} must be a number") from exc
    if not np.isfinite(f):
        raise InputError(f"{what} must be finite")
    return f


def probability(v, what: str) -> float:
    f = finite_float(v, what)
    if not 0.0 < f < 1.0:
        raise InputError(f"{what} must be strictly between 0 and 1")
    return f
