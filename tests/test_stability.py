# SPDX-License-Identifier: Apache-2.0
import math

import numpy as np
import pytest

import thuztra
from thuztra import InputError


def test_plateau_passes_and_spike_fails():
    plateau = {(a, b): 1.0 - 0.01 * (abs(a - 3) + abs(b - 3)) for a in range(6) for b in range(6)}
    r = thuztra.parameter_stability(plateau)
    assert r.value == 1.0 and r.passed
    spike = {(a, b): 0.1 for a in range(6) for b in range(6)}
    spike[(3, 3)] = 1.0
    r = thuztra.parameter_stability(spike)
    assert r.value == 0.0 and not r.passed
    assert "heuristic" in r.source.lower()


def test_no_neighbours_and_nonpositive_best_never_pass():
    r = thuztra.parameter_stability({(1,): 0.5})
    assert not r.passed and r.reason
    r = thuztra.parameter_stability(np.array([-0.3, -0.2, -0.25]))
    assert not r.passed and r.reason and math.isnan(r.value)


def test_rejects_nan_metric_in_mapping_and_empty():
    with pytest.raises(InputError):
        thuztra.parameter_stability({(1,): float("nan"), (2,): 1.0})
    with pytest.raises(InputError):
        thuztra.parameter_stability({})
