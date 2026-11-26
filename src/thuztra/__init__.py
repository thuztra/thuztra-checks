# SPDX-License-Identifier: Apache-2.0
"""thuztra: published overfitting checks for strategy backtests.

Each check is a pure function that returns a ``CheckResult`` with a value,
a cutoff, ``passed`` and the citation of its source. Checks are reported
one by one; this library never combines them into one overall result.
Any trial count you pass in is self-reported and is not verified.

No network access, no telemetry.
"""

__version__ = "0.1.0"

from ._validate import InputError
from .bootstrap import luck_check, stationary_bootstrap_indices, white_reality_check
from .pbo import pbo_cscv
from .report import THUZTRA_LINK, check_report, render_report, run_checks
from .result import CheckResult
from .sharpe import (deflated_sharpe_ratio, dsr_from_stats, expected_max_sharpe,
                     min_track_record_length, min_trl_from_stats,
                     probabilistic_sharpe_ratio, psr_from_stats, sharpe_stats,
                     trial_sharpe_variance)
from .splits import purged_kfold_splits, walk_forward_splits
from .stability import parameter_stability

__all__ = [
    "CheckResult", "InputError", "THUZTRA_LINK", "__version__",
    "check_report", "deflated_sharpe_ratio", "dsr_from_stats", "expected_max_sharpe",
    "luck_check", "min_track_record_length", "min_trl_from_stats", "parameter_stability",
    "pbo_cscv", "probabilistic_sharpe_ratio", "psr_from_stats", "purged_kfold_splits",
    "render_report", "run_checks", "sharpe_stats", "stationary_bootstrap_indices",
    "trial_sharpe_variance", "walk_forward_splits", "white_reality_check",
]
