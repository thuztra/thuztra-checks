# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

import thuztra
from thuztra import InputError


def _min_gap(train, test):
    return np.min(np.abs(train[:, None] - test[None, :]))


@pytest.mark.parametrize("expanding", [False, True])
def test_walk_forward_embargo(expanding):
    splits = list(thuztra.walk_forward_splits(200, 50, 20, embargo=5, expanding=expanding))
    assert splits
    for train, test in splits:
        assert train.max() < test.min()
        assert _min_gap(train, test) > 5  # no train index within embargo of a test index


@pytest.mark.parametrize("embargo", [0, 3, 10])
def test_purged_kfold_embargo_and_purge(embargo):
    n = 300
    rng = np.random.default_rng(4)
    label_end = np.minimum(np.arange(n) + rng.integers(0, 8, n), n - 1)
    covered = np.zeros(n, dtype=int)
    for train, test in thuztra.purged_kfold_splits(n, 5, embargo=embargo, label_end=label_end):
        covered[test] += 1
        assert np.intersect1d(train, test).size == 0
        # embargo, both sides of the test block
        assert _min_gap(train, test) > embargo
        # purge: no train label span overlaps the test label span
        a, span_end = test.min(), label_end[test].max()
        assert not np.any((train <= span_end) & (label_end[train] >= a))
    assert np.all(covered == 1)


def test_purged_kfold_rejects_bad_label_end():
    with pytest.raises(InputError):
        list(thuztra.purged_kfold_splits(10, 2, label_end=np.arange(10) - 1))


def test_walk_forward_rejects_too_long():
    with pytest.raises(InputError):
        list(thuztra.walk_forward_splits(10, 8, 5))
