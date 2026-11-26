# SPDX-License-Identifier: Apache-2.0
"""Adapters for vectorbt and backtesting.py results.

Duck-typed: this module never imports vectorbt, backtesting or pandas. It
only calls the attributes those libraries expose, so it also works with
any object shaped the same way.
"""

from __future__ import annotations

import numpy as np

from ._validate import InputError, as_matrix, as_returns


def _to_numpy(obj) -> np.ndarray:
    if hasattr(obj, "to_numpy"):
        obj = obj.to_numpy()
    try:
        return np.asarray(obj, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("could not convert returns to numbers") from exc


def _vbt_returns(portfolio) -> np.ndarray:
    ret = getattr(portfolio, "returns", None)
    if ret is None:
        raise InputError("object has no 'returns' (expected a vectorbt Portfolio)")
    if callable(ret):
        ret = ret()
    return _to_numpy(ret)


def returns_from_vectorbt(portfolio) -> np.ndarray:
    """Per-period returns of a single-column vectorbt ``Portfolio``.

    Uses ``portfolio.returns()``. Multi-column portfolios raise; use
    ``trial_matrix_from_vectorbt`` for those.
    """
    arr = _vbt_returns(portfolio)
    if arr.ndim == 2:
        if arr.shape[1] != 1:
            raise InputError("portfolio has several columns; use trial_matrix_from_vectorbt")
        arr = arr[:, 0]
    return as_returns(arr, min_len=3)


def trial_matrix_from_vectorbt(portfolio) -> np.ndarray:
    """T x N matrix from a multi-column vectorbt ``Portfolio`` (one column per trial)."""
    arr = _vbt_returns(portfolio)
    return as_matrix(arr, min_rows=4, min_cols=2)


def returns_from_backtesting(stats) -> np.ndarray:
    """Per-period returns from a backtesting.py ``Backtest.run()`` stats object.

    Reads ``stats['_equity_curve']['Equity']`` and returns
    equity[t] / equity[t-1] - 1. The first period has no prior value, so it
    is left out (it is not filled with NaN or 0).
    """
    curve = None
    try:
        curve = stats["_equity_curve"]
    except (KeyError, TypeError, IndexError):
        curve = getattr(stats, "_equity_curve", None)
    if curve is None:
        raise InputError("object has no '_equity_curve' (expected backtesting.py stats)")
    try:
        equity = curve["Equity"]
    except (KeyError, TypeError, IndexError) as exc:
        raise InputError("equity curve has no 'Equity' column") from exc
    eq = as_returns(_to_numpy(equity), min_len=4, what="equity curve")
    if np.any(eq <= 0.0):
        raise InputError("equity curve has zero or negative values")
    return eq[1:] / eq[:-1] - 1.0
