# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

import thuztra
from thuztra import InputError


def test_pbo_pure_noise_near_half():
    # Under pure noise the in-sample winner's out-of-sample rank is uniform,
    # so PBO should be near 0.5. One matrix's PBO is very noisy (sd ~0.18 across
    # seeds, measured), so average 30 seeded matrices; tolerance 0.1.
    vals = [thuztra.pbo_cscv(np.random.default_rng(s).normal(0.0, 0.01, (800, 20)),
                             n_partitions=16).value for s in range(30)]
    assert abs(np.mean(vals) - 0.5) < 0.1


def test_pbo_dominant_trial_near_zero():
    m = np.random.default_rng(12).normal(0.0, 0.01, (1600, 20))
    m[:, 7] += 0.01  # one trial with a large true edge
    r = thuztra.pbo_cscv(m, n_partitions=16)
    assert r.value < 0.02
    assert r.passed


def test_pbo_default_cutoff_is_papers_customary_level():
    # Bailey et al. (2015 revision, section 3.1, p. 14): reject when PBO > 0.05.
    m = np.random.default_rng(14).normal(0.0, 0.01, (400, 10))
    assert thuztra.pbo_cscv(m, n_partitions=8).cutoff == 0.05


@pytest.mark.parametrize("kw", [dict(n_partitions=15), dict(n_partitions=0)])
def test_pbo_rejects_bad_partitions(kw):
    m = np.random.default_rng(0).normal(size=(200, 5))
    with pytest.raises(InputError):
        thuztra.pbo_cscv(m, **kw)


def test_pbo_rejects_too_few_rows_or_trials_or_nan():
    with pytest.raises(InputError):
        thuztra.pbo_cscv(np.random.default_rng(0).normal(size=(20, 5)), n_partitions=16)
    with pytest.raises(InputError):
        thuztra.pbo_cscv(np.random.default_rng(0).normal(size=(200, 1)))
    m = np.random.default_rng(0).normal(size=(200, 5))
    m[3, 2] = np.nan
    with pytest.raises(InputError):
        thuztra.pbo_cscv(m)


def test_pbo_rejects_constant_trial():
    m = np.random.default_rng(0).normal(size=(200, 5))
    m[:, 1] = 0.001
    with pytest.raises(InputError):
        thuztra.pbo_cscv(m, n_partitions=4)
