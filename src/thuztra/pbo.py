# SPDX-License-Identifier: Apache-2.0
"""Probability of Backtest Overfitting via Combinatorially Symmetric
Cross-Validation (CSCV).

Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017). The
Probability of Backtest Overfitting. Journal of Computational Finance 20(4),
39-69 (SSRN working paper 2013/2015).

Algorithm (as in the paper):

1. Take the T x N matrix of trial returns (rows = time, columns = trials).
   Split the rows into S contiguous blocks of equal size (S even). Leading
   rows that do not fit are dropped and counted in ``details``.
2. For every way of choosing S/2 blocks as in-sample (C(S, S/2) ways), the
   other S/2 blocks are out-of-sample.
3. Pick n*, the trial with the best in-sample Sharpe ratio. Find its relative
   rank w in the out-of-sample Sharpe ratios, w = rank / (N + 1), with rank 1
   the worst (ties get the average rank). Logit: lambda = ln(w / (1 - w)).
4. PBO = share of combinations with lambda <= 0, i.e. where the in-sample
   winner lands at or below the out-of-sample median.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from ._validate import MIN_OBSERVATIONS, InputError, as_matrix, positive_int, probability
from .result import CheckResult

PBO_SOURCE = ("Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. "
              "(2017). The Probability of Backtest Overfitting. Journal of "
              "Computational Finance 20(4), 39-69.")

_MAX_COMBINATIONS = 2_000_000

# Section 3.1 of the paper (revised version, February 2015, p. 14): "a
# customary approach would be to reject models for which PBO is estimated to
# be greater than 0.05."
PBO_CUTOFF = 0.05


def pbo_cscv(trial_returns, n_partitions: int = 16,
             cutoff: float = PBO_CUTOFF) -> CheckResult:
    """PBO check on a T x N matrix of trial returns.

    ``cutoff`` default 0.05, the customary level named in the paper
    (section 3.1). Passes when PBO <= cutoff.
    """
    s = positive_int(n_partitions, "n_partitions", minimum=2)
    if s % 2 != 0:
        raise InputError("n_partitions must be even")
    cutoff = probability(cutoff, "cutoff")
    m = as_matrix(trial_returns, min_rows=max(2 * s, MIN_OBSERVATIONS), min_cols=2)
    t, n = m.shape
    block = t // s
    if block < 2:
        raise InputError("each partition needs at least 2 rows; use fewer partitions")
    dropped = t - block * s
    m = m[dropped:]
    blocks = m.reshape(s, block, n)
    bsum = blocks.sum(axis=1)                 # (S, N)
    bsq = (blocks * blocks).sum(axis=1)       # (S, N)

    k = math.comb(s, s // 2)
    if k > _MAX_COMBINATIONS:
        raise InputError("too many partition combinations; use fewer partitions")
    ind = np.zeros((k, s), dtype=float)
    for row, combo in enumerate(combinations(range(s), s // 2)):
        ind[row, list(combo)] = 1.0
    half = block * (s // 2)

    def _sharpe(mask: np.ndarray) -> np.ndarray:
        tot = mask @ bsum
        sq = mask @ bsq
        var = (sq - tot * tot / half) / (half - 1)
        # Treat rounding-level variance as zero (a constant block).
        if np.any(var <= 1e-12 * (sq / half)) or np.any(var <= 0.0):
            raise InputError("a trial is constant inside a partition; Sharpe is undefined")
        return (tot / half) / np.sqrt(var)

    sr_is = _sharpe(ind)
    sr_oos = _sharpe(1.0 - ind)
    best = np.argmax(sr_is, axis=1)
    ranks = rankdata(sr_oos, axis=1, method="average")
    r_best = ranks[np.arange(k), best]
    w = r_best / (n + 1.0)
    lam = np.log(w / (1.0 - w))
    pbo = float(np.mean(lam <= 0.0))
    return CheckResult(
        name="Probability of Backtest Overfitting (CSCV)", value=pbo, cutoff=cutoff,
        direction="<=", source=PBO_SOURCE, lesson_slug="probability-of-backtest-overfitting",
        details={"n_trials_in_matrix": n, "rows_used": int(block * s),
                 "rows_dropped": int(dropped), "n_partitions": s,
                 "n_combinations": k, "median_logit": float(np.median(lam))})
