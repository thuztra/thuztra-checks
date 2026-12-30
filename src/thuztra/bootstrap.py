# SPDX-License-Identifier: Apache-2.0
"""Stationary bootstrap, a luck check on one series, and White's Reality Check.

Stationary bootstrap: Politis, D. N. & Romano, J. P. (1994). The Stationary
Bootstrap. Journal of the American Statistical Association 89(428),
1303-1313. Blocks start at uniform random positions, block lengths are
geometric with mean ``mean_block``, and the series wraps around circularly.

Reality Check: White, H. (2000). A Reality Check for Data Snooping.
Econometrica 68(5), 1097-1126. This module uses White's non-studentised
statistic with a zero benchmark.

Default mean block length: round(T ** (1/3)). This is a rule of thumb that
follows the T^(1/3) growth rate of the optimal block length (Politis &
White 2004); their data-driven constant is NOT estimated here. Pass
``mean_block`` to set your own.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ._validate import (MIN_OBSERVATIONS, InputError, as_matrix, as_returns, finite_float, positive_int,
                        probability, require_variation)
from .result import CheckResult

BOOT_SOURCE = ("Politis, D. N. & Romano, J. P. (1994). The Stationary Bootstrap. "
               "Journal of the American Statistical Association 89(428), 1303-1313.")
WHITE_SOURCE = ("White, H. (2000). A Reality Check for Data Snooping. "
                "Econometrica 68(5), 1097-1126.")

_CHUNK_ELEMENTS = 4_000_000
_INDEX_CELLS = 65_536


def default_mean_block(n: int) -> float:
    return float(max(1, round(n ** (1.0 / 3.0))))


def stationary_bootstrap_indices(n: int, n_samples: int, mean_block: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """Return an (n_samples, n) array of stationary-bootstrap row indices."""
    n = positive_int(n, "n", minimum=1)
    n_samples = positive_int(n_samples, "n_samples", minimum=1)
    mean_block = finite_float(mean_block, "mean_block")
    if mean_block < 1.0:
        raise InputError("mean_block must be >= 1")
    p = 1.0 / mean_block
    new_block = rng.random((n_samples, n)) < p
    new_block[:, 0] = True
    idx = rng.integers(0, n, size=(n_samples, n))
    # idx holds a start for every cell; turn it into row indices in place, a few
    # rows at a time so the work stays in the processor's cache. Each block runs
    # from its first cell to the next block's first cell, so an index is the
    # block's start plus the distance from that first cell. Both are below n,
    # so one subtraction wraps the sum.
    rows = max(1, _INDEX_CELLS // n)
    cells = np.arange(min(rows, n_samples) * n)
    for i in range(0, n_samples, rows):
        part = idx[i:i + rows].reshape(-1)          # a view: idx is contiguous
        first = np.flatnonzero(new_block[i:i + rows])
        out = np.repeat(part[first] - first, np.diff(first, append=part.size))
        out += cells[:part.size]
        out -= n * (out >= n)
        part[:] = out
    return idx


def _index_chunks(n: int, n_boot: int, mean_block: float, rng: np.random.Generator,
                  width: int) -> Iterator[np.ndarray]:
    per = max(1, _CHUNK_ELEMENTS // max(1, n * width))
    done = 0
    while done < n_boot:
        size = min(per, n_boot - done)
        yield stationary_bootstrap_indices(n, size, mean_block, rng)
        done += size


def _resampled_means(centred: np.ndarray, n_boot: int, mean_block: float,
                     rng: np.random.Generator, width: int) -> Iterator[np.ndarray]:
    """Yield the mean over rows of each bootstrap sample, one chunk of samples at a time.

    Every chunk is gathered into the same memory: new memory for each chunk
    took about as long as the sums.
    """
    sample = None
    for idx in _index_chunks(centred.shape[0], n_boot, mean_block, rng, width):
        if sample is None:                          # the first chunk is the largest
            sample = np.empty(idx.shape + centred.shape[1:])
        # Every index is in range; mode="clip" lets take write straight to out.
        rows = np.take(centred, idx, axis=0, out=sample[:idx.shape[0]], mode="clip")
        yield rows.mean(axis=1)


def luck_check(returns, n_boot: int = 5000, mean_block: float | None = None,
               seed: int = 0, alpha: float = 0.05) -> CheckResult:
    """Block-bootstrap p-value for H0: mean return <= 0 against mean > 0.

    The bootstrap means are centred on the sample mean so they describe the
    null. p = (1 + #{mean* - mean >= mean}) / (n_boot + 1).
    Cutoff: ``alpha`` (default 0.05, the conventional level). Passes when
    p <= alpha. Seeded: the same seed gives the same p-value.
    """
    x = as_returns(returns, min_len=MIN_OBSERVATIONS)
    n_boot = positive_int(n_boot, "n_boot", minimum=100)
    alpha = probability(alpha, "alpha")
    require_variation(x)
    mb = default_mean_block(x.size) if mean_block is None else mean_block
    rng = np.random.default_rng(seed)
    mean = float(x.mean())
    centred = x - mean
    exceed = 0
    for boot in _resampled_means(centred, n_boot, mb, rng, 1):
        exceed += int(np.sum(boot >= mean))
    p = (1.0 + exceed) / (n_boot + 1.0)
    return CheckResult(
        name="Block-bootstrap luck check", value=p, cutoff=alpha, direction="<=",
        source=BOOT_SOURCE, lesson_slug="block-bootstrap-luck-check",
        details={"mean_return": mean, "n": int(x.size), "n_boot": n_boot,
                 "mean_block": float(mb), "seed": seed})


def white_reality_check(trial_returns, n_boot: int = 2000, mean_block: float | None = None,
                        seed: int = 0, alpha: float = 0.05) -> CheckResult:
    """White's Reality Check over N trials versus a zero benchmark.

    H0: no trial has a positive expected return. Statistic
    V = max_k sqrt(T) * mean_k. Bootstrap V*_b = max_k sqrt(T) * (mean*_k,b - mean_k),
    with ONE index draw shared by all columns (keeps cross-correlation).
    p = (1 + #{V* >= V}) / (n_boot + 1). Passes when p <= alpha.
    """
    m = as_matrix(trial_returns, min_rows=MIN_OBSERVATIONS, min_cols=1)
    n_boot = positive_int(n_boot, "n_boot", minimum=100)
    alpha = probability(alpha, "alpha")
    t, n = m.shape
    require_variation(m, "trial columns")
    mb = default_mean_block(t) if mean_block is None else mean_block
    rng = np.random.default_rng(seed)
    means = m.mean(axis=0)
    root_t = np.sqrt(t)
    v = float(root_t * means.max())
    # Row by row in memory: take() would copy a column-ordered matrix for every chunk.
    centred = np.ascontiguousarray(m - means)
    exceed = 0
    for boot in _resampled_means(centred, n_boot, mb, rng, n):      # (chunk, N)
        vstar = root_t * boot.max(axis=1)
        exceed += int(np.sum(vstar >= v))
    p = (1.0 + exceed) / (n_boot + 1.0)
    return CheckResult(
        name="White's Reality Check", value=p, cutoff=alpha, direction="<=",
        source=WHITE_SOURCE, lesson_slug="whites-reality-check",
        details={"statistic": v, "n_trials_in_matrix": n, "t": t, "n_boot": n_boot,
                 "mean_block": float(mb), "seed": seed})
