# SPDX-License-Identifier: Apache-2.0
import tracemalloc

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


def _plain_indices(n, n_samples, mean_block, rng):
    """The definition, one cell at a time: start a new block, or step on by one and wrap."""
    new_block = rng.random((n_samples, n)) < 1.0 / mean_block
    starts = rng.integers(0, n, size=(n_samples, n))
    out = np.empty((n_samples, n), dtype=starts.dtype)
    for i in range(n_samples):
        for t in range(n):
            fresh = t == 0 or new_block[i, t]
            out[i, t] = starts[i, t] if fresh else (out[i, t - 1] + 1) % n
    return out


@pytest.mark.parametrize("n, n_samples, mean_block", [
    (1, 4, 1.0), (7, 9, 20.0), (50, 1, 1e9), (500, 3, 1.0), (300, 40, 7.0), (2000, 5, 13.0),
    (300, 450, 7.0), (70_000, 2, 40.0)])  # the last two take more than one pass over the rows
def test_bootstrap_indices_match_the_plain_definition(n, n_samples, mean_block):
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(3):  # the same draws are used up, so later chunks match too
        got = thuztra.stationary_bootstrap_indices(n, n_samples, mean_block, a)
        want = _plain_indices(n, n_samples, mean_block, b)
        assert got.dtype == want.dtype and np.array_equal(got, want)


@pytest.mark.parametrize("t, n, n_boot", [(300, 1, 500), (300, 10, 1501), (60_000, 1, 150), (60_000, 7, 101)])
def test_p_values_match_the_plain_definition(t, n, n_boot):
    # Chunks of samples share one piece of memory; the last chunk is often a smaller one.
    m = np.random.default_rng(21).normal(0.0, 0.01, (t, n))
    block = float(max(1, round(t ** (1 / 3))))
    per = max(1, 4_000_000 // (t * n))

    def plain(data, observed):
        rng, best = np.random.default_rng(4), []
        for done in range(0, n_boot, per):
            idx = thuztra.stationary_bootstrap_indices(t, min(per, n_boot - done), block, rng)
            best += [(data[i] - data.mean(axis=0)).mean(axis=0).max() for i in idx]
        return (1 + sum(b >= observed for b in best)) / (n_boot + 1)

    if n == 1:
        assert thuztra.luck_check(m[:, 0], n_boot=n_boot, seed=4).value == plain(m, m[:, 0].mean())
    assert thuztra.white_reality_check(m, n_boot=n_boot, seed=4).value == plain(m, m.mean(axis=0).max())


def test_white_check_needs_no_extra_memory_for_a_column_ordered_matrix():
    # journal.returns_matrix and pandas give column-ordered arrays.
    m = np.random.default_rng(1).normal(0.0004, 0.01, (2520, 1000))
    peaks, values = [], []
    for order in "CF":
        x = np.array(m, order=order)
        tracemalloc.start()
        try:
            values.append(thuztra.white_reality_check(x, n_boot=100).value)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert values[0] == values[1]
    assert peaks[1] < peaks[0] + m.nbytes / 2, peaks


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
