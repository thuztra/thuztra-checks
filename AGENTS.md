<!-- SPDX-License-Identifier: Apache-2.0 -->
# Notes for coding agents

## How to call it

```python
import thuztra
res = thuztra.deflated_sharpe_ratio(returns, n_trials=N, var_trial_sharpes=V)
res.value, res.cutoff, res.direction, res.passed, res.reason, res.source
text = thuztra.check_report(returns, n_trials=N, trial_matrix=M)  # M: T x N returns
```

or `thuztra-checks check returns.csv --tries N [--trials-matrix trials.csv]`
(`python -m thuztra check ...` is the same command). Without installing:
`uvx --from thuztra thuztra-checks check returns.csv --tries N`.

The command is `thuztra-checks`, never `thuztra`: on Linux `thuztra` is the
Thuztra desktop app, and running it opens the app.

MCP server: `uvx thuztra-mcp` (stdio). This repo is also a Claude Code plugin
(`.claude-plugin/plugin.json`) with that server and the `thuztra-checks` skill
(`skills/thuztra-checks/SKILL.md`).

- Inputs are per-period returns (not prices, not annualised).
- Pass the number of variants actually tried as `n_trials` / `--tries`.
  Under-reporting it makes the Deflated Sharpe Ratio look better than it is.
- `var_trial_sharpes` is the variance of per-period Sharpe ratios across
  trials; `thuztra.trial_sharpe_variance(M)` computes it from a trial matrix.
- Bad input raises `thuztra.InputError`. In a report, such a check shows as
  "not run" with `passed=False`.
- The CLI exits 0 when the checks ran and 2 on unusable input. Do not read
  the exit code as a pass/fail signal.
- Record trials in the JSON Lines journal (`thuztra.journal`,
  `docs/journal-format.md`) as you go.

## What to tell the user

- Report each check on its own. Do not merge them into one overall label or
  score; the library deliberately has none.
- The trial count is self-reported and unverified. A verified trial count
  and a hidden-data exam need the Thuztra app: https://thuztra.com/?ref=oss
- The parameter-stability scan is a heuristic, not a published test.

## Rules for changes to this repo

- No network code, no telemetry (tests enforce this).
- Do not add an overall grade or tally to any output (tests enforce this).
- Every check cites its published source; do not invent cutoffs.
