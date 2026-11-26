# SPDX-License-Identifier: Apache-2.0
"""Every data check: bad input raises InputError or returns passed=False with a reason."""
import math

import numpy as np
import pytest

import thuztra
from thuztra import InputError
from thuztra.report import render_report, run_checks

_rng = np.random.default_rng(0)
_good = _rng.normal(0.003, 0.01, 200)
_nan = _good.copy()
_nan[17] = np.nan
_inf = _good.copy()
_inf[3] = np.inf
SERIES = {"empty": [], "short": [0.01, 0.011, 0.012], "short29": list(_good[:29]),
          "nan": _nan, "inf": _inf, "constant": np.full(200, 0.001)}


def _as_matrix(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.empty((0, 4))
    return np.column_stack([x, x * 0.5 + 0.0001, x[::-1], x * 2])


CHECKS = {
    "psr": lambda x: thuztra.probabilistic_sharpe_ratio(x),
    "dsr": lambda x: thuztra.deflated_sharpe_ratio(x, 10, 1e-4),
    "mintrl": lambda x: thuztra.min_track_record_length(x),
    "luck": lambda x: thuztra.luck_check(x, n_boot=200),
    "white": lambda x: thuztra.white_reality_check(_as_matrix(x), n_boot=200),
    "pbo": lambda x: thuztra.pbo_cscv(_as_matrix(x), n_partitions=4),
}


@pytest.mark.parametrize("check", sorted(CHECKS))
@pytest.mark.parametrize("case", sorted(SERIES))
def test_bad_input_never_passes(check, case):
    try:
        r = CHECKS[check](SERIES[case])
    except InputError:
        return
    assert r.passed is False and r.reason, (check, case, r)


@pytest.mark.parametrize("n_trials", [float("inf"), float("nan"), -1, 0, "many"])
def test_bad_trial_count_never_crashes_or_passes_dsr(n_trials):
    res = run_checks(_good, n_trials, var_trial_sharpes=1e-4, n_boot=200)
    dsr = [r for r in res if r.name == "Deflated Sharpe Ratio"][0]
    assert dsr.passed is False and dsr.reason
    assert "self-reported" in render_report(res, n_trials)


def test_not_run_value_is_nan():
    r = thuztra.deflated_sharpe_ratio(_good, 10, None)
    assert math.isnan(r.value)
