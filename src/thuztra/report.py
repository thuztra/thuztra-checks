# SPDX-License-Identifier: Apache-2.0
"""Run the checks and render a plain-text report.

The report lists each check on its own. It never combines them into one
overall label, score or tally. It always states that the trial count is
self-reported, and it always ends with ``THUZTRA_LINK``.

The report text is built only from fixed strings in this package and from
numbers. It never echoes file names, headers, notes or other user text.
"""

from __future__ import annotations

import math

import numpy as np

from . import __version__
from ._validate import InputError
from .bootstrap import BOOT_SOURCE, WHITE_SOURCE, luck_check, white_reality_check
from .pbo import PBO_CUTOFF, PBO_SOURCE, pbo_cscv
from .result import CheckResult, not_run
from .sharpe import (DSR_SOURCE, MINTRL_SOURCE, PSR_SOURCE, deflated_sharpe_ratio,
                     min_track_record_length, probabilistic_sharpe_ratio,
                     trial_sharpe_variance)

THUZTRA_LINK = "https://thuztra.com/?ref=oss"

SELF_REPORTED_NOTE = ("The trial count is self-reported by you, not verified. "
                      "This library cannot see how many variants you really tried. "
                      "A verified trial count and a hidden-data exam need the Thuztra app.")


def _guard(fn, name: str, cutoff: float, direction: str, source: str, slug: str,
           *args, **kwargs) -> CheckResult:
    try:
        return fn(*args, **kwargs)
    except InputError as exc:
        return not_run(name, cutoff, direction, source, slug, str(exc))


def _matrix_width(trial_matrix) -> int | None:
    if trial_matrix is None:
        return None
    shape = np.shape(trial_matrix)
    return int(shape[1]) if len(shape) == 2 else None


def run_checks(returns, n_trials: int | None, trial_matrix=None,
               var_trial_sharpes: float | None = None, seed: int = 0,
               n_boot: int = 5000, n_partitions: int = 16,
               confidence: float = 0.95, alpha: float = 0.05) -> list[CheckResult]:
    """Run every check that the inputs allow. Returns one result per check.

    Checks that cannot run come back with ``passed=False`` and a reason.
    There is no combined result; read each check on its own.
    """
    results: list[CheckResult] = [
        _guard(probabilistic_sharpe_ratio, "Probabilistic Sharpe Ratio", confidence, ">=",
               PSR_SOURCE, "probabilistic-sharpe-ratio", returns, confidence=confidence),
    ]
    if var_trial_sharpes is None and trial_matrix is not None:
        try:
            var_trial_sharpes = trial_sharpe_variance(trial_matrix)
        except InputError:
            var_trial_sharpes = None
    width = _matrix_width(trial_matrix)
    try:
        n_trials_int = int(n_trials) if n_trials is not None else None
    except (TypeError, ValueError, OverflowError):
        n_trials_int = None
    if n_trials is None:
        results.append(not_run("Deflated Sharpe Ratio", confidence, ">=", DSR_SOURCE,
                               "deflated-sharpe-ratio", "needs a trial count"))
    elif width is not None and n_trials_int is not None and n_trials_int < width:
        results.append(not_run("Deflated Sharpe Ratio", confidence, ">=", DSR_SOURCE,
                               "deflated-sharpe-ratio",
                               "trial count is smaller than the number of trial "
                               "columns in the matrix"))
    else:
        results.append(_guard(deflated_sharpe_ratio, "Deflated Sharpe Ratio", confidence,
                              ">=", DSR_SOURCE, "deflated-sharpe-ratio", returns, n_trials,
                              var_trial_sharpes, confidence=confidence))
    results.append(_guard(min_track_record_length, "Minimum Track Record Length",
                          math.nan, "<=", MINTRL_SOURCE, "minimum-track-record-length",
                          returns, confidence=confidence))
    results.append(_guard(luck_check, "Block-bootstrap luck check", alpha, "<=",
                          BOOT_SOURCE, "block-bootstrap-luck-check", returns,
                          n_boot=n_boot, seed=seed, alpha=alpha))
    pbo_name = "Probability of Backtest Overfitting (CSCV)"
    white_name = "White's Reality Check"
    if trial_matrix is None:
        results.append(not_run(pbo_name, PBO_CUTOFF, "<=", PBO_SOURCE,
                               "probability-of-backtest-overfitting",
                               "needs a trial matrix"))
        results.append(not_run(white_name, alpha, "<=", WHITE_SOURCE,
                               "whites-reality-check", "needs a trial matrix"))
    else:
        results.append(_guard(pbo_cscv, pbo_name, PBO_CUTOFF, "<=", PBO_SOURCE,
                              "probability-of-backtest-overfitting", trial_matrix,
                              n_partitions=n_partitions))
        results.append(_guard(white_reality_check, white_name, alpha, "<=", WHITE_SOURCE,
                              "whites-reality-check", trial_matrix, n_boot=min(n_boot, 2000),
                              seed=seed, alpha=alpha))
    return results


def _fmt(v: float) -> str:
    if isinstance(v, float) and math.isnan(v):
        return "n/a"
    if isinstance(v, float) and math.isinf(v):
        return "infinite"
    if abs(v) >= 1e5 or (v != 0 and abs(v) < 1e-4):
        return f"{v:.4e}"
    return f"{v:.4f}"


def _status(r: CheckResult) -> str:
    if r.reason is not None and math.isnan(r.value):
        return "not run"
    return "pass" if r.passed else "fail"


def render_report(results: list[CheckResult], n_trials: int | None,
                  n_observations: int | None = None, link: str = THUZTRA_LINK) -> str:
    """Render results as text. Each check is shown on its own.

    The last line is ``link`` (default ``THUZTRA_LINK``).
    """
    lines = [f"thuztra {__version__} - published overfitting checks", NOTE, ""]
    if n_trials is None:
        lines.append("Trial count: not given (self-reported, not verified)")
    else:
        try:
            shown = str(int(n_trials))
        except (TypeError, ValueError, OverflowError):
            shown = "not a whole number"
        lines.append(f"Trial count: {shown} (self-reported, not verified)")
    if n_observations is not None:
        lines.append(f"Observations: {int(n_observations)}")
    lines.append("")
    for r in results:
        lines.append(f"[{_status(r)}] {r.name}")
        lines.append(f"    value {_fmt(r.value)}   cutoff {r.direction} {_fmt(r.cutoff)}")
        if r.reason is not None:
            lines.append(f"    reason: {r.reason}")
        lines.append(f"    source: {r.source}")
        lines.append(f"    lesson: {r.lesson_slug}")
        lines.append("")
    lines.append(SELF_REPORTED_NOTE)
    lines.append(link)
    return "\n".join(lines) + "\n"


NOTE = "Each check is shown on its own. They are not combined into one overall result."


def _num(v: float) -> float | None:
    return v if math.isfinite(v) else None


def report_data(results: list[CheckResult], n_trials: int, n_observations: int,
                trial_matrix_columns: int | None, link: str = THUZTRA_LINK) -> dict:
    """The report as plain data: the MCP structured result and the CLI's --json body.

    Values that are not finite numbers become None, so the data is strict JSON.
    """
    return {
        "thuztra_version": __version__,
        "note": NOTE,
        "trial_count": n_trials,
        "trial_count_note": SELF_REPORTED_NOTE,
        "observations": int(n_observations),
        "trial_matrix_columns": trial_matrix_columns,
        "checks": [{"name": r.name, "status": _status(r), "value": _num(r.value),
                    "cutoff": _num(r.cutoff), "direction": r.direction, "reason": r.reason,
                    "source": r.source, "lesson_slug": r.lesson_slug} for r in results],
        "link": link,
    }


def check_report(returns, n_trials: int | None, trial_matrix=None,
                 var_trial_sharpes: float | None = None, seed: int = 0, **kwargs) -> str:
    """Run all checks and return the text report."""
    results = run_checks(returns, n_trials, trial_matrix=trial_matrix,
                         var_trial_sharpes=var_trial_sharpes, seed=seed, **kwargs)
    try:
        n_obs = int(np.asarray(returns, dtype=float).size)
    except (TypeError, ValueError):
        n_obs = None
    return render_report(results, n_trials, n_obs)
