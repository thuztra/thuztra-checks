<!-- SPDX-License-Identifier: Apache-2.0 -->
# thuztra-checks

The command for [thuztra](https://pypi.org/project/thuztra/), the open
overfitting checks for trading-strategy backtests. This package only adds
the `thuztra-checks` command; the code is in `thuztra` (same version).

```bash
uvx thuztra-checks check returns.csv --tries 30
```

or `pipx install thuztra-checks`. `returns.csv` holds one column of
per-period returns from any backtest; `--tries` is how many strategy variants
you tried. Each check is reported on its own with its value, cutoff and source
paper. There is no overall grade, and the trial count you pass is
self-reported and not verified.

For the MCP server, use `uvx thuztra-mcp`. Full documentation:
https://github.com/thuztra/thuztra-checks

Apache License 2.0.
