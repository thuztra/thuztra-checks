<!-- SPDX-License-Identifier: Apache-2.0 -->
# thuztra

Published overfitting checks for trading-strategy backtests, in plain Python.
Each check is a pure function with a citation. Apache-2.0. No network calls,
no telemetry. Depends on numpy and scipy only.

Want to learn the method behind each check? The lessons and the course are at
[Thuztra Learn](https://learn.thuztra.com/?ref=github).

## Install

```bash
pip install thuztra             # from PyPI
pip install 'thuztra[pandas]'   # with pandas input support
pip install -e '.[test]'        # from a clone of this repo, with pytest
```

## 60-second example

```python
import numpy as np
import thuztra

rng = np.random.default_rng(0)
returns = rng.normal(0.0008, 0.01, 1000)          # your strategy's daily returns
trials = rng.normal(0.0, 0.01, (1000, 30))        # returns of every variant you tried

r = thuztra.probabilistic_sharpe_ratio(returns)
print(r.value, r.cutoff, r.passed, r.source)

print(thuztra.check_report(returns, n_trials=30, trial_matrix=trials))
```

Command line:

```bash
python -m thuztra check returns.csv --tries 30
python -m thuztra check returns.csv --tries 30 --trials-matrix trials.csv
```

`returns.csv` holds one column of per-period returns (an optional date
column first and an optional header row are fine). `trials.csv` holds one
column per trial.

## The checks

| Check | Function | Source |
|-------|----------|--------|
| Probabilistic Sharpe Ratio | `probabilistic_sharpe_ratio` | Bailey & López de Prado (2012) |
| Deflated Sharpe Ratio | `deflated_sharpe_ratio` | Bailey & López de Prado (2014) |
| Minimum Track Record Length | `min_track_record_length` | Bailey & López de Prado (2012) |
| Probability of Backtest Overfitting (CSCV) | `pbo_cscv` | Bailey, Borwein, López de Prado & Zhu (2017) |
| Block-bootstrap luck check | `luck_check` | Politis & Romano (1994) |
| White's Reality Check | `white_reality_check` | White (2000) |
| Walk-forward / purged k-fold splits | `walk_forward_splits`, `purged_kfold_splits` | López de Prado (2018) |
| Parameter-stability scan | `parameter_stability` | heuristic, no published test |

Each check returns a `CheckResult` with `value`, `cutoff`, `direction`,
`passed`, `source`, `lesson_slug`, `reason` and `details`. Bad input (NaN,
too short, constant) raises `thuztra.InputError`, or, inside the report,
shows the check as "not run" with a reason. A check never passes on input
it could not use.

Conventions: Sharpe ratios are per period (not annualised); the standard
deviation uses `ddof=1`; kurtosis is non-excess (normal = 3).
Checks on a return series need at least 30 observations (a library floor,
not a value from the papers). The PBO cutoff is 0.05, the customary level
named in Bailey et al., section 3.1.

## What it does NOT do

- **No overall grade.** Every check is reported on its own. The library
  never combines them into one label, score or tally, and the CLI exit code
  is 0 whenever the checks ran.
- **The trial count is self-reported.** You type it in (`--tries`), or it
  comes from your own trial journal (`docs/journal-format.md`). Nothing here
  can verify it. Every report says so.
- No hidden-data exam, no verified trial count, no calibrated thresholds.
  Those are part of the Thuztra app (https://thuztra.com/?ref=oss).

## Licence

Apache License 2.0. See `LICENSE`.
