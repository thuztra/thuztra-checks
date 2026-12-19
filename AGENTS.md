<!-- SPDX-License-Identifier: Apache-2.0 -->
# Notes for coding agents

## First steps

```bash
thuztra-checks demo                 # the checks on bundled sample data: the tool works
thuztra-checks doctor               # versions, and which MCP server command works here
thuztra-checks check returns.csv --tries 30 --json
```

- `--json` prints one object that follows `schemas/check-output.v1.json`
  (`schema_version` 1): a report, or `{"error": {"code", "message", "fix"}}`.
- Exit codes: 0 the checks ran (read each status; 0 is not "passed"), 2 bad
  input or arguments (stderr has `error:` and `fix:`), 3 internal error.
  The npm launcher adds 127 (no uv) and 1 (uv older than 0.8.4).
- MCP server: `uvx thuztra-mcp` needs uv; `npx -y thuztra-mcp@0.5.0` needs
  Node and uv; without uv, `pipx install thuztra-mcp` and run `thuztra-mcp`.
  Run `thuztra-checks doctor` before you write an MCP config.
- Give returns, not prices. Prices, equity curves and gross returns (1 + r)
  are refused with the fix.
- Nothing leaves the machine at run time: the CLI and the stdio MCP server
  make no network calls and send no telemetry.

## How to call it

```python
import thuztra
res = thuztra.deflated_sharpe_ratio(returns, n_trials=N, var_trial_sharpes=V)
res.value, res.cutoff, res.direction, res.passed, res.reason, res.source
text = thuztra.check_report(returns, n_trials=N, trial_matrix=M)  # M: T x N returns
```

or `thuztra-checks check returns.csv --tries N [--trials-matrix trials.csv]`
(`python -m thuztra check ...` is the same command). After a QuantConnect or
LEAN backtest: `thuztra-checks check --from-lean <id>.json --tries N` reads
daily returns from the full result file (MCP: `lean_result_json_path`).
Without installing:
`uvx --from thuztra thuztra-checks check returns.csv --tries N`.

The command is `thuztra-checks`, never `thuztra`: on Linux `thuztra` is the
Thuztra desktop app, and running it opens the app.

MCP server: `uvx thuztra-mcp` (stdio). This repo is also a Claude Code plugin
marketplace; the plugin is in `plugins/thuztra-checks/`, with the server
started by `uv run` from a hash-pinned `uv.lock` and the `thuztra-checks`
skill. The root `skills/thuztra-checks/SKILL.md` is the copy for
`npx skills add` and Codex.

After each release is published, pin it in the plugin:
`python3 scripts/plugin_lock.py bump <version>` (it accepts only files this
repo's publish run built), then open a PR. Once a month, or when the daily
`plugin` job says so, run `python3 scripts/plugin_lock.py relock`. Never edit
`plugins/thuztra-checks/uv.lock` or `plugins/pin.json` by hand: CI re-locks
from scratch and fails on any difference.

- Inputs are per-period returns (not prices, not annualised).
- Pass the number of variants actually tried as `n_trials` / `--tries`.
  Under-reporting it makes the Deflated Sharpe Ratio look better than it is.
- `var_trial_sharpes` is the variance of per-period Sharpe ratios across
  trials; `thuztra.trial_sharpe_variance(M)` computes it from a trial matrix.
- Bad input raises `thuztra.InputError`. In a report, such a check shows as
  "not run" with `passed=False`.
- The CLI exits 0 when the checks ran, 2 on unusable input and 3 on an
  internal error. Do not read the exit code as a pass/fail signal.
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
