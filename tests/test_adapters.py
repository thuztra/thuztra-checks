# SPDX-License-Identifier: Apache-2.0
import sys

import numpy as np
import pytest

from thuztra import InputError
from thuztra.adapters import returns_from_backtesting, returns_from_vectorbt, trial_matrix_from_vectorbt


class _Series:
    def __init__(self, data):
        self._d = np.asarray(data, dtype=float)

    def to_numpy(self):
        return self._d


class _VbtPortfolio:
    def __init__(self, data):
        self._data = data

    def returns(self):
        return _Series(self._data)


def test_vectorbt_stub():
    r = returns_from_vectorbt(_VbtPortfolio([0.01, -0.01, 0.02, 0.0]))
    assert r.tolist() == [0.01, -0.01, 0.02, 0.0]
    m = trial_matrix_from_vectorbt(_VbtPortfolio(np.ones((5, 3)) * 0.01))
    assert m.shape == (5, 3)
    with pytest.raises(InputError):
        returns_from_vectorbt(_VbtPortfolio(np.ones((5, 3))))
    with pytest.raises(InputError):
        returns_from_vectorbt(_VbtPortfolio([0.01, np.nan, 0.02, 0.0]))


def test_backtesting_stub():
    stats = {"_equity_curve": {"Equity": _Series([100.0, 110.0, 99.0, 99.0, 108.9])}}
    r = returns_from_backtesting(stats)
    np.testing.assert_allclose(r, [0.1, -0.1, 0.0, 0.1])
    with pytest.raises(InputError):
        returns_from_backtesting({"_equity_curve": {"Equity": _Series([100.0, 0.0, 1.0, 2.0])}})
    with pytest.raises(InputError):
        returns_from_backtesting({})


def test_adapters_import_no_optional_libs():
    for name in ("vectorbt", "backtesting", "pandas"):
        if name in sys.modules:
            continue
        import thuztra.adapters  # noqa: F401
        assert name not in sys.modules
