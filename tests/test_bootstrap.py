# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

import thuztra
from thuztra import InputError


def test_luck_check_deterministic_with_seed():
    x = np.random.default_rng(5).normal(0.0005, 0.01, 500)
    a = thuztra.luck_check(x, n_boot=1000, seed=42)
    b = thuztra.luck_check(x, n_boot=1000, seed=42)
    assert a.value == b.value


def test_luck_check_strong_drift_significant():
    x = np.random.default_rng(6).normal(0.005, 0.01, 500)
    r = thuztra.luck_check(x, n_boot=2000, seed=1)
    assert r.value < 0.05 and r.passed


def test_luck_check_zero_mean_noise_not_significant():
    x = np.random.default_rng(8).normal(0.0, 0.01, 500)  # raw seeded draw, true mean 0
    r = thuztra.luck_check(x, n_boot=2000, seed=1)
    assert r.value > 0.05 and not r.passed


def test_white_deterministic_with_seed():
    m = np.random.default_rng(9).normal(0.0, 0.01, (300, 10))
    a = thuztra.white_reality_check(m, n_boot=500, seed=3)
    b = thuztra.white_reality_check(m, n_boot=500, seed=3)
    assert a.value == b.value


def test_white_strong_drift_significant():
    m = np.random.default_rng(10).normal(0.0, 0.01, (500, 10))
    m[:, 4] += 0.005
    r = thuztra.white_reality_check(m, n_boot=1000, seed=2)
    assert r.value < 0.05 and r.passed


def test_white_zero_mean_noise_not_significant():
    m = np.random.default_rng(13).normal(0.0, 0.01, (500, 10))  # raw seeded draws
    r = thuztra.white_reality_check(m, n_boot=1000, seed=2)
    assert r.value > 0.05 and not r.passed


def test_bootstrap_indices_in_range_and_blocky():
    rng = np.random.default_rng(0)
    idx = thuztra.stationary_bootstrap_indices(100, 50, 10.0, rng)
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() < 100
    steps = np.diff(idx, axis=1)
    continued = np.mean((steps == 1) | (steps == -99))
    assert 0.8 < continued < 0.97  # about 1 - 1/mean_block


@pytest.mark.parametrize("bad", [[], [0.01] * 5, [0.0] * 50, [0.01, np.nan] * 20])
def test_luck_check_rejects_bad_input(bad):
    with pytest.raises(InputError):
        thuztra.luck_check(bad, n_boot=200)


def test_constant_float_series_raises_not_huge_sharpe():
    # np.std of np.full(n, 0.001) is ~2e-19, not 0: must still be rejected.
    x = np.full(300, 0.001)
    for fn in (thuztra.probabilistic_sharpe_ratio, thuztra.min_track_record_length,
               thuztra.luck_check):
        with pytest.raises(InputError):
            fn(x)
    m = np.random.default_rng(0).normal(0, 0.01, (300, 4))
    m[:, 2] = 0.001
    with pytest.raises(InputError):
        thuztra.white_reality_check(m, n_boot=200)
