# SPDX-License-Identifier: Apache-2.0
"""Walk-forward and purged k-fold splitters with an embargo.

López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley.
Chapter 7 (purged k-fold cross-validation, embargo) and chapter 12
(walk-forward backtesting).

Both generators yield ``(train_indices, test_indices)`` as sorted int arrays.

Embargo convention (stated plainly): the book applies the embargo only to
training observations AFTER a test block (before it, purging handles
overlap). This library applies it on BOTH sides, so no training index is
within ``embargo`` observations of any test index. That is a strict
superset of the book's rule: it can only drop more training data.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ._validate import InputError, positive_int

SPLITS_SOURCE = ("López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley. "
                 "Chapter 7 (purged k-fold, embargo) and chapter 12 (walk-forward).")


def walk_forward_splits(n: int, train_size: int, test_size: int, embargo: int = 0,
                        expanding: bool = False,
                        step: int | None = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield walk-forward splits over ``n`` time-ordered observations.

    Each test window follows its training window with ``embargo`` skipped
    observations in between. ``expanding=True`` keeps the training start at
    0; otherwise the window rolls with fixed ``train_size``. ``step``
    defaults to ``test_size`` (non-overlapping test windows).
    """
    n = positive_int(n, "n", minimum=2)
    train_size = positive_int(train_size, "train_size", minimum=1)
    test_size = positive_int(test_size, "test_size", minimum=1)
    embargo = positive_int(embargo, "embargo", minimum=0)
    step = test_size if step is None else positive_int(step, "step", minimum=1)
    if train_size + embargo + test_size > n:
        raise InputError("train_size + embargo + test_size is larger than n")
    test_start = train_size + embargo
    while test_start + test_size <= n:
        train_end = test_start - embargo          # exclusive
        train_start = 0 if expanding else train_end - train_size
        yield (np.arange(train_start, train_end),
               np.arange(test_start, test_start + test_size))
        test_start += step


def purged_kfold_splits(n: int, n_splits: int = 5, embargo: int = 0,
                        label_end=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield purged k-fold splits with an embargo.

    ``label_end[i]`` is the index of the last observation that the label of
    observation i depends on (``t1`` in the book); default ``label_end[i] = i``.
    Test folds are contiguous. A training observation is purged when its
    label span [i, label_end[i]] overlaps the test fold's label span
    [first_test, max(label_end over the test fold)]. Then every training
    index within ``embargo`` of a test index (either side) is dropped.
    """
    n = positive_int(n, "n", minimum=2)
    n_splits = positive_int(n_splits, "n_splits", minimum=2)
    embargo = positive_int(embargo, "embargo", minimum=0)
    if n_splits > n:
        raise InputError("n_splits is larger than n")
    idx = np.arange(n)
    if label_end is None:
        ends = idx.copy()
    else:
        ends = np.asarray(label_end)
        if ends.shape != (n,) or not np.issubdtype(ends.dtype, np.integer):
            raise InputError("label_end must be an integer array of length n")
        if np.any(ends < idx) or np.any(ends >= n):
            raise InputError("label_end[i] must be in [i, n - 1]")
    for fold in np.array_split(idx, n_splits):
        a, b = int(fold[0]), int(fold[-1])
        span_end = int(ends[a:b + 1].max())
        keep = (idx < a) | (idx > b)
        keep &= ~((idx <= span_end) & (ends >= a))          # purge overlap
        # Embargo: after the test label span (as in the book's PurgedKFold,
        # which starts training at max(t1 of test) + embargo) and, as this
        # library's extension, before the first test index too.
        keep &= ~((idx >= a - embargo) & (idx <= span_end + embargo))
        yield idx[keep], fold.copy()
