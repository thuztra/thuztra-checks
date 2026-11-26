# SPDX-License-Identifier: Apache-2.0
"""Parameter-stability scan.

This is a heuristic, not a published statistical test. It asks: around the
best parameter set, do the neighbouring parameter sets score nearly as well?
A best point surrounded by much worse neighbours is an isolated peak, which
often means the backtest was fitted to noise. No paper is cited because the
specific rule below (share of neighbours within X% of the best) is a common
practitioner rule of thumb, not a result with a known error rate.

Neighbours: grid points whose position differs from the best point by at
most one grid step on every parameter axis (excluding the best point).
"Within X%": metric >= best * (1 - tolerance). This needs best > 0, so a
best metric of zero or below cannot pass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import product

import numpy as np

from ._validate import InputError, finite_float, probability
from .result import CheckResult, not_run

STABILITY_SOURCE = ("Heuristic (no published test): share of grid neighbours "
                    "whose metric is within a tolerance of the best point.")
_SLUG = "parameter-stability"
_NAME = "Parameter-stability scan"


def _grid_from_mapping(grid: Mapping) -> np.ndarray:
    if not grid:
        raise InputError("parameter grid is empty")
    keys = [k if isinstance(k, tuple) else (k,) for k in grid]
    dims = {len(k) for k in keys}
    if len(dims) != 1:
        raise InputError("all grid keys must have the same number of parameters")
    d = dims.pop()
    axes = []
    for j in range(d):
        try:
            axes.append(sorted({k[j] for k in keys}))
        except TypeError as exc:
            raise InputError("parameter values on one axis must be comparable") from exc
    pos = [{v: i for i, v in enumerate(ax)} for ax in axes]
    arr = np.full([len(ax) for ax in axes], np.nan)
    for k, metric in zip(keys, grid.values()):
        val = finite_float(metric, "grid metric")
        arr[tuple(pos[j][k[j]] for j in range(d))] = val
    return arr


def parameter_stability(grid, tolerance: float = 0.10,
                        min_share: float = 0.5) -> CheckResult:
    """Share of the best point's grid neighbours within ``tolerance`` of it.

    ``grid``: a mapping ``{(p1, p2, ...): metric}`` (higher is better) or an
    N-d array of metrics (NaN marks a missing grid point). ``tolerance``
    default 0.10 (10%), ``min_share`` default 0.5: both are arbitrary
    heuristic settings, not published values. Passes when share >= min_share.
    """
    tolerance = probability(tolerance, "tolerance")
    min_share = probability(min_share, "min_share")
    if isinstance(grid, Mapping):
        arr = _grid_from_mapping(grid)
    else:
        try:
            arr = np.asarray(grid, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InputError("grid must be numeric") from exc
        if arr.size == 0 or arr.ndim == 0:
            raise InputError("parameter grid is empty")
        if np.any(np.isinf(arr)):
            raise InputError("grid metric contains infinite values")
    if np.all(np.isnan(arr)):
        raise InputError("parameter grid has no values")
    best_pos = np.unravel_index(int(np.nanargmax(arr)), arr.shape)
    best = float(arr[best_pos])
    neigh = []
    for off in product((-1, 0, 1), repeat=arr.ndim):
        if not any(off):
            continue
        p = tuple(b + o for b, o in zip(best_pos, off))
        if all(0 <= q < s for q, s in zip(p, arr.shape)) and not math.isnan(arr[p]):
            neigh.append(float(arr[p]))
    details = {"best_metric": best, "n_neighbours": len(neigh),
               "tolerance": tolerance, "heuristic": True}
    if not neigh:
        return not_run(_NAME, min_share, ">=", STABILITY_SOURCE, _SLUG,
                       "the best point has no neighbours on the grid")
    if not best > 0.0:
        return CheckResult(name=_NAME, value=float("nan"), cutoff=min_share,
                           direction=">=", source=STABILITY_SOURCE, lesson_slug=_SLUG,
                           reason="best metric is zero or below; a percentage "
                                  "tolerance is undefined", details=details)
    floor = best * (1.0 - tolerance)
    share = sum(v >= floor for v in neigh) / len(neigh)
    return CheckResult(name=_NAME, value=share, cutoff=min_share, direction=">=",
                       source=STABILITY_SOURCE, lesson_slug=_SLUG, details=details)
