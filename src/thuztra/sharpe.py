# SPDX-License-Identifier: Apache-2.0
"""Sharpe-ratio based checks: PSR, DSR and Minimum Track Record Length.

Conventions used throughout (stated, not hidden):

* All Sharpe ratios are per period (not annualised). If you pass a variance
  of trial Sharpe ratios to the DSR, it must be in the same per-period units.
* Sample Sharpe ratio = mean / standard deviation with ``ddof=1``.
* Skewness and kurtosis are the plain (biased) sample moment estimates,
  ``scipy.stats.skew(bias=True)`` and ``scipy.stats.kurtosis(fisher=False,
  bias=True)``. Kurtosis is NOT excess kurtosis: a normal sample gives 3.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from ._validate import (MIN_OBSERVATIONS, InputError, as_matrix, as_returns, finite_float, positive_int,
                        probability, require_variation)
from .result import CheckResult, not_run

EULER_MASCHERONI = 0.5772156649015329

PSR_SOURCE = ("Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio "
              "Efficient Frontier. Journal of Risk 15(2), 3-44.")
DSR_SOURCE = ("Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe "
              "Ratio: Correcting for Selection Bias, Backtest Overfitting and "
              "Non-Normality. Journal of Portfolio Management 40(5), 94-107.")
MINTRL_SOURCE = PSR_SOURCE

_NORM = stats.norm


def sharpe_stats(returns) -> tuple[float, int, float, float]:
    """Return (per-period Sharpe, n, skewness, kurtosis) of a return series.

    Raises InputError on NaN, fewer than MIN_OBSERVATIONS values, or a
    constant series.
    """
    x = as_returns(returns, min_len=MIN_OBSERVATIONS)
    require_variation(x)
    sd = float(np.std(x, ddof=1))
    if not sd > 0.0 or not math.isfinite(sd):
        raise InputError("returns have zero variance; Sharpe ratio is undefined")
    sr = float(np.mean(x)) / sd
    skew = float(stats.skew(x, bias=True))
    kurt = float(stats.kurtosis(x, fisher=False, bias=True))
    if not (math.isfinite(skew) and math.isfinite(kurt)):
        raise InputError("could not compute skewness or kurtosis")
    return sr, int(x.size), skew, kurt


def _sr_std_term(sr: float, skew: float, kurt: float) -> float:
    """sqrt(1 - skew*SR + (kurt-1)/4 * SR^2), the non-normal SR std factor."""
    v = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if not v > 0.0:
        raise InputError("skewness/kurtosis give a non-positive variance term; "
                         "check the moments (kurtosis is non-excess, normal = 3)")
    return math.sqrt(v)


def psr_from_stats(sr: float, n: int, skew: float, kurt: float,
                   sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio from summary statistics.

    PSR(SR*) = Phi( (SR - SR*) * sqrt(n - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2) )

    with SR the per-period sample Sharpe, n the number of observations,
    g3 the skewness and g4 the (non-excess) kurtosis. Bailey & López de
    Prado (2012), eq. for PSR.
    """
    sr = finite_float(sr, "sharpe")
    n = positive_int(n, "n", minimum=2)
    skew = finite_float(skew, "skew")
    kurt = finite_float(kurt, "kurtosis")
    sr_benchmark = finite_float(sr_benchmark, "sr_benchmark")
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / _sr_std_term(sr, skew, kurt)
    return float(_NORM.cdf(z))


def probabilistic_sharpe_ratio(returns, sr_benchmark: float = 0.0,
                               confidence: float = 0.95) -> CheckResult:
    """PSR check: probability the true Sharpe exceeds ``sr_benchmark``.

    Cutoff: ``confidence`` (default 0.95, the conventional level used in the
    paper's examples). Passes when PSR >= confidence.
    """
    confidence = probability(confidence, "confidence")
    sr, n, skew, kurt = sharpe_stats(returns)
    value = psr_from_stats(sr, n, skew, kurt, sr_benchmark)
    return CheckResult(
        name="Probabilistic Sharpe Ratio", value=value, cutoff=confidence,
        direction=">=", source=PSR_SOURCE, lesson_slug="probabilistic-sharpe-ratio",
        details={"sharpe_per_period": sr, "n": n, "skew": skew, "kurtosis": kurt,
                 "sr_benchmark": float(sr_benchmark)})


def expected_max_sharpe(n_trials: int, var_trial_sharpes: float) -> float:
    """Expected maximum of ``n_trials`` Sharpe ratios under a zero true Sharpe.

    E[max SR] ~= sqrt(V) * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)))

    with g the Euler-Mascheroni constant, N the number of independent trials
    and V the variance of the trials' Sharpe ratios (Bailey & López de Prado
    2014, the SR_0 threshold). For N = 1 there is no selection, so 0.
    """
    n = positive_int(n_trials, "n_trials", minimum=1)
    v = finite_float(var_trial_sharpes, "var_trial_sharpes")
    if v < 0.0:
        raise InputError("var_trial_sharpes must be >= 0")
    if n == 1:
        return 0.0
    g = EULER_MASCHERONI
    return math.sqrt(v) * ((1.0 - g) * float(_NORM.ppf(1.0 - 1.0 / n))
                           + g * float(_NORM.ppf(1.0 - 1.0 / (n * math.e))))


def dsr_from_stats(sr: float, n: int, skew: float, kurt: float,
                   n_trials: int, var_trial_sharpes: float) -> float:
    """Deflated Sharpe Ratio: PSR with benchmark SR_0 = expected max Sharpe."""
    sr0 = expected_max_sharpe(n_trials, var_trial_sharpes)
    return psr_from_stats(sr, n, skew, kurt, sr_benchmark=sr0)


def trial_sharpe_variance(trial_returns) -> float:
    """Variance (ddof=1) of per-period Sharpe ratios across trial columns."""
    m = as_matrix(trial_returns, min_rows=3, min_cols=2)
    require_variation(m, "trial columns")
    sd = m.std(axis=0, ddof=1)
    if np.any(sd <= 0.0):
        raise InputError("a trial column has zero variance")
    srs = m.mean(axis=0) / sd
    return float(np.var(srs, ddof=1))


def deflated_sharpe_ratio(returns, n_trials: int, var_trial_sharpes: float | None,
                          confidence: float = 0.95) -> CheckResult:
    """DSR check for the selected strategy's ``returns``.

    ``n_trials`` is the number of strategy variants tried (self-reported by
    the caller; this library cannot verify it). ``var_trial_sharpes`` is the
    variance of the per-period Sharpe ratios across those trials. If it is
    None the check does not run: a default of 0 would turn the DSR back into
    the PSR and hide the selection effect.

    Cutoff: ``confidence`` (default 0.95). Passes when DSR >= confidence.
    """
    confidence = probability(confidence, "confidence")
    slug = "deflated-sharpe-ratio"
    if var_trial_sharpes is None:
        return not_run("Deflated Sharpe Ratio", confidence, ">=", DSR_SOURCE, slug,
                       "needs the variance of the trial Sharpe ratios "
                       "(pass a trial matrix or the variance itself)")
    n_trials = positive_int(n_trials, "n_trials", minimum=1)
    v = finite_float(var_trial_sharpes, "var_trial_sharpes")
    if n_trials > 1 and not v > 0.0:
        return not_run("Deflated Sharpe Ratio", confidence, ">=", DSR_SOURCE, slug,
                       "variance of the trial Sharpe ratios is zero with more than "
                       "one trial; that would make the deflation vanish")
    sr, n, skew, kurt = sharpe_stats(returns)
    sr0 = expected_max_sharpe(n_trials, var_trial_sharpes)
    value = psr_from_stats(sr, n, skew, kurt, sr_benchmark=sr0)
    return CheckResult(
        name="Deflated Sharpe Ratio", value=value, cutoff=confidence,
        direction=">=", source=DSR_SOURCE, lesson_slug=slug,
        details={"sharpe_per_period": sr, "n": n, "skew": skew, "kurtosis": kurt,
                 "n_trials": n_trials, "var_trial_sharpes": float(var_trial_sharpes),
                 "expected_max_sharpe": sr0})


def min_trl_from_stats(sr: float, skew: float, kurt: float,
                       sr_benchmark: float = 0.0, confidence: float = 0.95) -> float:
    """Minimum Track Record Length, in number of observations.

    MinTRL = 1 + (1 - g3*SR + (g4 - 1)/4 * SR^2) * (Z_alpha / (SR - SR*))^2

    Bailey & López de Prado (2012). Z_alpha = Phi^-1(confidence). Returns
    +inf when SR <= SR* (no track record length is enough).
    """
    sr = finite_float(sr, "sharpe")
    skew = finite_float(skew, "skew")
    kurt = finite_float(kurt, "kurtosis")
    sr_benchmark = finite_float(sr_benchmark, "sr_benchmark")
    confidence = probability(confidence, "confidence")
    if sr <= sr_benchmark:
        return math.inf
    term = _sr_std_term(sr, skew, kurt) ** 2
    z = float(_NORM.ppf(confidence))
    return 1.0 + term * (z / (sr - sr_benchmark)) ** 2


def min_track_record_length(returns, sr_benchmark: float = 0.0,
                            confidence: float = 0.95) -> CheckResult:
    """MinTRL check: is the track record long enough at ``confidence``?

    value = MinTRL (observations needed); cutoff = observations available.
    Passes when MinTRL <= n.
    """
    sr, n, skew, kurt = sharpe_stats(returns)
    value = min_trl_from_stats(sr, skew, kurt, sr_benchmark, confidence)
    reason = None
    if not math.isfinite(value):
        reason = "Sharpe ratio is not above the benchmark"
    return CheckResult(
        name="Minimum Track Record Length", value=value, cutoff=float(n),
        direction="<=", source=MINTRL_SOURCE, lesson_slug="minimum-track-record-length",
        reason=reason,
        details={"sharpe_per_period": sr, "n": n, "skew": skew, "kurtosis": kurt,
                 "sr_benchmark": float(sr_benchmark), "confidence": float(confidence)})
