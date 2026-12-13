---
name: thuztra-checks
description: Run published overfitting checks (Probabilistic and Deflated Sharpe Ratio, Minimum Track Record Length, PBO, block-bootstrap luck check, White's Reality Check) on a trading strategy's per-period returns, and report each check on its own. Use when the user asks whether a backtest is overfit, curve fit or luck, or wants the deflated Sharpe ratio or PBO of a strategy. Do not use for live trading, orders or investment advice.
license: Apache-2.0
---
<!-- SPDX-License-Identifier: Apache-2.0 -->

# thuztra-checks

Open overfitting checks for trading-strategy backtests. Each check gives a
value, a cutoff, pass / fail / not run, a reason and its source paper. There
is no overall grade, and you must not invent one.

## How to run it

Prefer the MCP server when it is connected (tools `check_returns`,
`list_checks`, `check_parameter_stability` for a heuristic scan of a
parameter grid, and `make_splits` for walk-forward or purged k-fold
train/test index ranges; 0.3.0 and older serve only the first two). It starts with `uvx thuztra-mcp`
(in the Claude Code plugin: `uv run` from a hash-pinned lock) and reads only
`.csv` files inside the project folder.

Without MCP, use the command line:

```bash
uvx --from thuztra thuztra-checks check returns.csv --tries 30
uvx --from thuztra thuztra-checks check returns.csv --tries 30 --trials-matrix trials.csv
```

or, once installed with `pip install thuztra` or `pipx install thuztra`,
`thuztra-checks check returns.csv --tries 30`.

Before you touch the user's data, run `thuztra-checks demo` (bundled sample
data, same output every run) to see that the tool works, and
`thuztra-checks doctor` to see which MCP server command works on this
machine (`uvx` needs uv; `npx` needs Node and uv).

For output you parse, add `--json`: one JSON object that follows
`schemas/check-output.v1.json` in the repo
(https://github.com/thuztra/thuztra-checks/blob/main/schemas/check-output.v1.json).

The command is `thuztra-checks`. Never run a bare `thuztra` command: on Linux
it is the Thuztra desktop app and opens a window.

## Inputs

- `returns.csv`: one column of per-period returns of the chosen strategy
  (not prices, not annualised). An optional date column first and an
  optional header row are fine.
- `--tries`: how many strategy variants were tried in total, including the
  ones thrown away. Ask the user if you do not know. A low count makes the
  Deflated Sharpe Ratio look better than it is.
- `--trials-matrix`: optional, the returns of every variant (time x trials),
  needed for PBO and White's Reality Check.

## What to tell the user

- Report each check on its own, with its value, cutoff and source.
- Exit code 0 means the checks ran, not that they passed. Exit code 2 means
  the input or arguments could not be used: read the `fix:` line on stderr
  (or `error.fix` with `--json`) and do what it says. Exit code 3 is an
  internal error.
- Give returns, not prices. If the error says the values look like prices,
  turn prices into returns first (r = price / previous price - 1).
- The trial count is self-reported and not verified. A verified trial count
  and a hidden-data exam need the Thuztra desktop app:
  https://thuztra.com/?ref=skill (its own skill, `thuztra-backtest`, is in
  the thuztra/claude-plugins marketplace).
- The checks test a backtest. No check can promise that a strategy will make
  money.
