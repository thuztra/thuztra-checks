<!-- SPDX-License-Identifier: Apache-2.0 -->
# thuztra

<!-- mcp-name: io.github.thuztra/thuztra-checks -->

Published overfitting checks for trading-strategy backtests, in plain Python.
Each check is a pure function with a citation. Apache-2.0. No network calls,
no telemetry. Depends on numpy and scipy only.

Want to learn the method behind each check? The lessons and the course are at
[Thuztra Learn](https://learn.thuztra.com/?ref=github).

## Install

```bash
pip install thuztra             # from PyPI
pipx install thuztra            # or: just the thuztra-checks command, in its own venv
pip install 'thuztra[pandas]'   # with pandas input support
pip install -e '.[test]'        # from a clone of this repo, with pytest
```

Run it once without installing (needs [uv](https://docs.astral.sh/uv/)):

```bash
uvx thuztra-checks check returns.csv --tries 30         # the thuztra-checks package pins thuztra
npx -y thuztra-checks@0.2.2 check returns.csv --tries 30 # from npm: runs the same PyPI version through uv
```

The npm packages `thuztra`, `thuztra-checks` and `thuztra-mcp` are launchers:
each runs one exact PyPI version through uv, from pypi.org only (any uv.toml
or `UV_INDEX_URL` in your folder or shell is ignored). They never install a
`thuztra` command, because that is the Thuztra desktop app's.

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
thuztra-checks check returns.csv --tries 30
thuztra-checks check returns.csv --tries 30 --trials-matrix trials.csv
```

`python -m thuztra check ...` runs the same command. The command is named
`thuztra-checks` because `thuztra` is the Thuztra desktop app's command on
Linux.

`returns.csv` holds one column of per-period returns (an optional date
column first and an optional header row are fine). `trials.csv` holds one
column per trial.

## MCP server

The same checks as tools for coding agents (Claude Code, Codex, Gemini CLI,
Cursor and other MCP clients), over stdio:

```bash
uvx thuztra-mcp                      # the thuztra-mcp package pins thuztra[mcp]
npx -y thuztra-mcp@0.2.2             # from npm, same server; pin the version in MCP configs
pip install 'thuztra[mcp]' && thuztra-checks mcp      # or, in your own venv
```

Claude Code plugin (the MCP server plus a skill that says when and how to
use the checks), from this repo:

```bash
/plugin install thuztra-checks --marketplace thuztra/thuztra-checks
```

On Claude Code versions before 2.1.275, run
`/plugin marketplace add thuztra/thuztra-checks` first, then
`/plugin install thuztra-checks@thuztra-checks`.
Any agent that reads skills can add the skill with
`npx skills add thuztra/thuztra-checks`. The skill for the Thuztra desktop
app (`thuztra-backtest`) is in the
[thuztra/claude-plugins](https://github.com/thuztra/claude-plugins) marketplace.

Claude Code:

```bash
claude mcp add thuztra -- uvx thuztra-mcp
```

Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.thuztra]
command = "uvx"
args = ["thuztra-mcp"]
```

Gemini CLI (`.gemini/settings.json`):

```json
{ "mcpServers": { "thuztra": { "command": "uvx", "args": ["thuztra-mcp"] } } }
```

Two tools:

- `check_returns`: runs the six checks of the report on per-period returns
  (inline `returns`, or `returns_csv_path`), with `tries` and an optional
  `trials_matrix_csv_path`. Each check comes back on its own: value, cutoff,
  status (pass, fail or not run), reason and source. There is no overall
  result. `isError` is set only when the input could not be used, never
  because a check failed. Every result states that the trial count is
  self-reported and ends with https://thuztra.com/?ref=mcp.
- `list_checks`: what each check computes, what it needs and its source.

Files: the server reads only regular `.csv` files inside the project folder.
The project folder is the roots your MCP client sends; if the client sends
none, it is the folder the server was started in (never `/`, your home
folder or a folder above it). Paths must be absolute. Symlinks that lead outside the folder,
pipes, devices and Windows network or device paths are refused, all with
the same message, which never repeats the path or the file's content.

Limits: files up to 32 MiB and 100,000 rows; a trial matrix up to 256
columns and 2,000,000 cells; up to 100,000 inline returns; each return
between -100 and 100; `tries` a whole number from 1 to 1,000,000,000. The
bootstrap size, partitions and seed are not exposed (library defaults). One call runs
at a time.

Telemetry: the server makes no network calls and sends nothing unless you
configure OpenTelemetry yourself. The MCP SDK depends on `opentelemetry-api`,
which does nothing until an OpenTelemetry SDK and exporter are installed and
set up; then its spans can carry tool arguments such as file paths.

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
