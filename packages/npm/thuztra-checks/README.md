# thuztra-checks

Open overfitting checks for trading-strategy backtests, as the
`thuztra-checks` command. This npm package runs the
[thuztra](https://pypi.org/project/thuztra/) Python package (same version)
through [uv](https://docs.astral.sh/uv/), which you need installed.

```bash
npx -y thuztra-checks@0.2.2 check returns.csv --tries 30
```

`returns.csv` holds one column of per-period returns from any backtest.
`--tries` is how many strategy variants you tried. Each check is reported on
its own with its value, cutoff and source paper. There is no overall grade,
and the trial count you pass is self-reported and not verified.

The command is `thuztra-checks`, never `thuztra`: on Linux, `thuztra` is
the Thuztra desktop app's own command.

Without npm: `uvx thuztra-checks check returns.csv --tries 30`.
Documentation: https://github.com/thuztra/thuztra-checks

Apache License 2.0.
