# SPDX-License-Identifier: Apache-2.0
import math
from statistics import NormalDist

import numpy as np
import pytest
from scipy import stats

import thuztra
from thuztra import InputError


def test_psr_hand_computed():
    # Expected value hand-computed with Python's stdlib only (statistics.NormalDist,
    # math), from the PSR formula of Bailey & López de Prado (2012):
    #   z = (0.08 - 0.02) * sqrt(499) / sqrt(1 - (-0.7)(0.08) + (5.5 - 1)/4 * 0.08^2)
    #   PSR = Phi(z) = 0.9031742183924206
    got = thuztra.psr_from_stats(0.08, 500, -0.7, 5.5, sr_benchmark=0.02)
    assert got == pytest.approx(0.9031742183924206, abs=1e-6)


def test_psr_from_returns_uses_sample_moments():
    rng = np.random.default_rng(7)
    x = rng.standard_t(5, 400) * 0.01 + 0.001
    sr = x.mean() / x.std(ddof=1)
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    z = sr * math.sqrt(len(x) - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr)
    r = thuztra.probabilistic_sharpe_ratio(x)
    assert r.value == pytest.approx(NormalDist().cdf(z), abs=1e-9)
    assert r.passed == (r.value >= 0.95)


def test_dsr_paper_example():
    # Source: Bailey & López de Prado (2014), numerical example (PDF page 10):
    # annualised SR 2.5 on T = 1250 daily obs, N = 100 trials, annualised
    # variance of trial SRs 0.5, skew -3, kurtosis 10 (non-excess); the paper
    # prints SR_0 ~ 0.1132 (per period), DSR = 0.9004, and DSR 0.9505 for N = 46.
    # Checked to 5e-5. The 1e-6 check is test_dsr_hand_computed.
    sr = 2.5 / math.sqrt(250)
    v = 0.5 / 250
    assert thuztra.expected_max_sharpe(100, v) == pytest.approx(0.1132, abs=5e-5)
    assert thuztra.dsr_from_stats(sr, 1250, -3.0, 10.0, 100, v) == pytest.approx(0.9004, abs=5e-5)
    assert thuztra.dsr_from_stats(sr, 1250, -3.0, 10.0, 46, v) == pytest.approx(0.9505, abs=5e-5)


def test_dsr_hand_computed():
    # Hand-computed with stdlib only (NormalDist.inv_cdf, gamma = 0.5772156649015329):
    #   SR_0 = sqrt(0.0004) * ((1-g) * Phi^-1(1 - 1/50) + g * Phi^-1(1 - 1/(50e)))
    #        = 0.04552606186840696
    #   DSR  = Phi((0.12 - SR_0) * sqrt(749) / sqrt(1 + 0.5*0.12 + 3/4*0.12^2))
    #        = 0.9755612681923841
    assert thuztra.expected_max_sharpe(50, 0.0004) == pytest.approx(0.04552606186840696, abs=1e-6)
    assert thuztra.dsr_from_stats(0.12, 750, -0.5, 4.0, 50, 0.0004) == pytest.approx(
        0.9755612681923841, abs=1e-6)


def test_min_trl_hand_computed():
    # Hand-computed with stdlib only from Bailey & López de Prado (2012):
    #   MinTRL = 1 + (1 - (-1)(0.1) + (6-1)/4 * 0.01) * (Phi^-1(0.95) / 0.1)^2
    #          = 301.99170926811445
    got = thuztra.min_trl_from_stats(0.1, -1.0, 6.0, sr_benchmark=0.0, confidence=0.95)
    assert got == pytest.approx(301.99170926811445, abs=1e-6)


def test_min_trl_round_trip_psr():
    # PSR evaluated at n = MinTRL equals the confidence level (same formula, solved for n).
    sr, g3, g4 = 0.07, -0.4, 4.5
    mtrl = thuztra.min_trl_from_stats(sr, g3, g4, 0.0, 0.95)
    z = sr * math.sqrt(mtrl - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr)
    assert NormalDist().cdf(z) == pytest.approx(0.95, abs=1e-9)


def test_min_trl_not_above_benchmark_fails():
    rng = np.random.default_rng(3)
    x = rng.normal(-0.001, 0.01, 300)
    r = thuztra.min_track_record_length(x)
    assert math.isinf(r.value) and r.passed is False and r.reason


def test_dsr_without_variance_is_not_run():
    x = np.random.default_rng(1).normal(0.002, 0.01, 500)
    r = thuztra.deflated_sharpe_ratio(x, 10, None)
    assert r.passed is False and r.reason and math.isnan(r.value)


def test_dsr_single_trial_equals_psr():
    x = np.random.default_rng(2).normal(0.001, 0.01, 500)
    assert thuztra.deflated_sharpe_ratio(x, 1, 0.01).value == pytest.approx(
        thuztra.probabilistic_sharpe_ratio(x).value)


def test_more_trials_lowers_dsr():
    x = np.random.default_rng(2).normal(0.001, 0.01, 500)
    a = thuztra.deflated_sharpe_ratio(x, 10, 0.001).value
    b = thuztra.deflated_sharpe_ratio(x, 1000, 0.001).value
    assert b < a


@pytest.mark.parametrize("bad", [[], [0.01], [0.01, 0.02], [0.01, 0.011, 0.012],
                                 list(np.random.default_rng(0).normal(0.01, 0.001, 29)),
                                 [0.01, float("nan"), 0.0, 0.02],
                                 [0.01, float("inf"), 0.0], [0.01] * 50])
def test_sharpe_checks_reject_bad_input(bad):
    for fn in (thuztra.probabilistic_sharpe_ratio, thuztra.min_track_record_length):
        with pytest.raises(InputError):
            fn(bad)
    with pytest.raises(InputError):
        thuztra.deflated_sharpe_ratio(bad, 10, 0.001)


def test_too_short_strong_series_does_not_pass_in_report():
    # Self-attack finding: 3 points gave PSR 0.99995 and passed=True.
    from thuztra.report import run_checks
    for r in run_checks([0.01, 0.011, 0.012], 1, var_trial_sharpes=0.0, n_boot=200):
        assert r.passed is False and r.reason


def test_dsr_zero_variance_with_many_trials_is_not_run():
    # Zero variance with N > 1 would make DSR equal PSR (no deflation).
    x = np.random.default_rng(2).normal(0.002, 0.01, 500)
    r = thuztra.deflated_sharpe_ratio(x, 50, 0.0)
    assert r.passed is False and r.reason
