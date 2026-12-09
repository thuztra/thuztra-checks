# SPDX-License-Identifier: Apache-2.0
"""Class check for attack class 9: values so large that sums overflow.

Probed finding: [1e308]*150 + [-1e308]*150 gave a NaN mean, and the luck
check and PBO then showed passed=True. The class check sits in the shared
validators (as_returns / as_matrix), so every check that reads a series or a
matrix rejects such input before any arithmetic.
"""
import warnings

import numpy as np
import pytest

import thuztra
from thuztra import InputError
from thuztra.report import run_checks


def _p3_series(mag=1e308):
    big = np.concatenate([np.full(150, mag), np.full(150, -mag)])
    big[0] = mag / 2
    return big


def _p4_matrix():
    col = _p3_series()
    rng = np.random.default_rng(1)
    return np.column_stack([col, col[::-1] * 0.9, rng.normal(0, 0.01, 300)])


SERIES_CHECKS = {
    "psr": lambda x: thuztra.probabilistic_sharpe_ratio(x),
    "dsr": lambda x: thuztra.deflated_sharpe_ratio(x, 10, 1e-4),
    "mintrl": lambda x: thuztra.min_track_record_length(x),
    "luck": lambda x: thuztra.luck_check(x, n_boot=200),
}
MATRIX_CHECKS = {
    "pbo": lambda m: thuztra.pbo_cscv(m),
    "white": lambda m: thuztra.white_reality_check(m, n_boot=200),
    "sharpe_var": lambda m: thuztra.trial_sharpe_variance(m),
}


def _never_passes(fn, arg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = fn(arg)
        except InputError:
            return
    if isinstance(r, float):  # trial_sharpe_variance returns a number
        assert np.isfinite(r), r
        return
    assert r.passed is False, r


# Boundary magnitudes: just under and over the point where the sum of
# squares of 300 values stops being finite (about 7.7e152).
MAGS = [1e308, 2e307, 1e300, 1e200, 1e160, 8e152, 7e152, 1e100]


@pytest.mark.parametrize("mag", MAGS)
@pytest.mark.parametrize("check", sorted(SERIES_CHECKS))
def test_overflow_input_never_passes(check, mag):
    _never_passes(SERIES_CHECKS[check], _p3_series(mag))


@pytest.mark.parametrize("mag", MAGS)
@pytest.mark.parametrize("check", sorted(MATRIX_CHECKS))
def test_overflow_matrix_never_passes(check, mag):
    col = _p3_series(mag)
    rng = np.random.default_rng(1)
    m = np.column_stack([col, col[::-1] * 0.9, rng.normal(0, 0.01, 300)])
    _never_passes(MATRIX_CHECKS[check], m)


def test_overflow_p3_p4_rejected_by_validators():
    with pytest.raises(InputError):
        thuztra.luck_check(_p3_series(), n_boot=200)
    for fn in (thuztra.pbo_cscv, thuztra.white_reality_check):
        with pytest.raises(InputError):
            fn(_p4_matrix())


def test_overflow_report_never_passes():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_checks(_p3_series(), 5, trial_matrix=_p4_matrix(), n_boot=200)
    assert [r.passed for r in res] == [False] * len(res)
    assert all(r.reason for r in res)


def test_ordinary_returns_still_run():
    rng = np.random.default_rng(0)
    x = rng.normal(0.001, 0.01, 300)
    assert thuztra.luck_check(x, n_boot=200).reason is None
