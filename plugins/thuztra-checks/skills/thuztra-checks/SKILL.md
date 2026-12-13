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

Use the MCP server's tools: `check_returns` for the published checks on
returns, `list_checks` to describe them, `check_parameter_stability` for a
parameter grid, and `make_splits` for train/test ranges. This plugin
starts the server with uv from a lock file that pins every package by hash.
The server reads only `.csv` files inside the project folder.

If the tools are not connected, do not install or run the checks another
way. Tell the user what the server needs: uv 0.6.12 or newer
(https://docs.astral.sh/uv/getting-started/installation/), Python 3.12 or
newer (`uv python install 3.12` gives one), and a network connection on the
first start, which downloads about 60 MB from PyPI. On Intel Macs the server
cannot start; it needs an Apple silicon Mac, Linux or Windows.

## Inputs

- `returns_csv_path`: a `.csv` file with one column of per-period returns of
  the chosen strategy (not prices, not annualised). An optional date column
  first and an optional header row are fine. Short series can go inline in
  `returns` instead.
- `tries`: how many strategy variants were tried in total, including the
  ones thrown away. Ask the user if you do not know. A low count makes the
  Deflated Sharpe Ratio look better than it is.
- `trials_matrix_csv_path`: optional, the returns of every variant (time x
  trials), needed for PBO and White's Reality Check.

## What to tell the user

- Report each check on its own, with its value, cutoff and source.
- A result means the checks ran, not that they passed. When a tool call
  returns an error, read its text and do what it says.
- Give returns, not prices. If the error says the values look like prices,
  turn prices into returns first (r = price / previous price - 1).
- The trial count is self-reported and not verified. A verified trial count
  and a hidden-data exam need the Thuztra desktop app:
  https://thuztra.com/?ref=skill (its own skill, `thuztra-backtest`, is in
  the thuztra/claude-plugins marketplace).
- The checks test a backtest. No check can promise that a strategy will make
  money.
