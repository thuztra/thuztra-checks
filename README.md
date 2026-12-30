<!-- SPDX-License-Identifier: Apache-2.0 -->
# thuztra: overfitting and data-snooping checks for trading backtests

<!-- mcp-name: io.github.thuztra/thuztra-checks -->

[![thuztra/thuztra-checks MCP server](https://glama.ai/mcp/servers/thuztra/thuztra-checks/badges/score.svg)](https://glama.ai/mcp/servers/thuztra/thuztra-checks)

You give it a backtest's returns and the returns of every version you tried, and
it shows, check by check, whether luck alone could explain the result.

Published overfitting and data-snooping checks for trading-strategy backtests,
in plain Python: Deflated Sharpe, PBO, White's Reality Check, and purged,
embargoed train/test splits. Each check is a pure function with a citation. Apache-2.0. No network calls,
no telemetry. Depends on numpy and scipy only.

## What is covered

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

Not covered: combinatorial purged cross-validation, triple-barrier labels,
fractional differentiation, information-driven bars, and Hansen's SPA test.
The libraries below have them.

## How it compares

Read from each project's own pages and code on 23 December 2026. "No" means
the installed release does not have it. "?" means the project's pages do not
mention it and we did not run it.

| Library | Deflated Sharpe | PBO | Reality Check or SPA | Purged splits | Combinatorial purged CV | Labels, bars, fractional differentiation | Licence |
|---|---|---|---|---|---|---|---|
| thuztra | Yes | Yes | Reality Check | Yes | No | No | Apache-2.0 |
| [purgedcv](https://pypi.org/project/purgedcv/) | Yes | Yes | No | Yes | Yes | No | MIT |
| [ml4t-diagnostic](https://github.com/ml4t/diagnostic) | Yes | Yes | Reality Check | Yes | Yes | Yes, in [ml4t-engineer](https://github.com/ml4t/engineer) | MIT |
| [skfolio](https://skfolio.org/) | Yes | No | No | Yes | Yes | No | BSD-3-Clause |
| [arch](https://github.com/bashtage/arch) | No | No | Both, plus StepM and MCS | No | No | No | NCSA |
| [mlfinpy](https://github.com/baobach/mlfinpy) | No | No | No | Yes | In the code; raised an error in our run of 0.1.3 | Yes | MIT |
| [pypbo](https://github.com/esvhd/pypbo) | Yes | Yes | ? | ? | ? | ? | AGPL-3.0 |
| [DaruFinance/deflated-sharpe](https://github.com/DaruFinance/deflated-sharpe) | Yes | ? | ? | ? | ? | ? | MIT |

Use purgedcv, skfolio or ml4t-diagnostic for combinatorial purged
cross-validation, mlfinpy for labels and bars, and arch for the SPA test.

Want to learn the method behind each check? The lessons and the course are at
[Thuztra Learn](https://learn.thuztra.com/?ref=github).

## For AI agents

Install or run, one line per route:

```bash
uvx thuztra-checks check returns.csv --tries 30           # uv, no install
pipx install thuztra-checks                               # own venv; then: thuztra-checks ...
npx -y thuztra-checks@0.5.2 check returns.csv --tries 30  # npm launcher (needs Node AND uv)
npx skills add thuztra/thuztra-checks                     # the skill, for agents that read skills
```

Check that the tool works before you touch user data, and check the machine:

```bash
thuztra-checks demo            # the checks on bundled sample data, same output every run
thuztra-checks demo --json
thuztra-checks doctor          # Python, package, MCP, uv and Node; says which MCP command works here
thuztra-checks --version
```

Machine-readable output: `thuztra-checks check returns.csv --tries 30 --json`
prints one JSON object that follows
[schemas/check-output.v1.json](https://github.com/thuztra/thuztra-checks/blob/main/schemas/check-output.v1.json)
(`schema_version` 1): a report, or an error with `code`, `message` and `fix`.
Text stays the default output.

Exit codes:

| Code | Meaning |
|------|---------|
| 0 | The checks ran. Read each check's status; 0 does not mean they passed. |
| 2 | Bad input or arguments. stderr has `error:` and a `fix:` line with the command or format that works. |
| 3 | Internal error (a bug). Please report it at https://github.com/thuztra/thuztra-checks/issues |
| 127, 1 | From the npm launcher only: uv is missing (127) or older than 0.8.4 (1). |

MCP server: pick the line that works on your machine (`thuztra-checks doctor`
tells you). `uvx` needs uv. `npx` needs Node and uv (the npm package runs the
PyPI package through uv). Without uv, run `pipx install thuztra-mcp` and use
the command `thuztra-mcp`.

Claude Code:

```bash
claude mcp add thuztra -- uvx thuztra-mcp
claude mcp add thuztra -- npx -y thuztra-mcp@0.5.2
```

Codex:

```bash
codex mcp add thuztra -- uvx thuztra-mcp
codex mcp add thuztra -- npx -y thuztra-mcp@0.5.2
```

or in `~/.codex/config.toml`:

```toml
[mcp_servers.thuztra]
command = "uvx"
args = ["thuztra-mcp"]
# or: command = "npx", args = ["-y", "thuztra-mcp@0.5.2"]
```

The skill as a Codex plugin:

```bash
codex plugin marketplace add thuztra/thuztra-checks
codex plugin add thuztra-checks@thuztra-checks
```

Privacy: the CLI and the stdio MCP server run on your machine. At run time
nothing leaves it: no network calls and no telemetry (a test blocks sockets
and runs every module). Installing through pip, pipx, uvx or npx downloads
the packages from PyPI or npm. The OpenTelemetry note under "MCP server"
below applies to the MCP SDK. The Claude Code plugin has its own Privacy
Policy in [plugins/thuztra-checks/README.md](plugins/thuztra-checks/README.md).

The command is `thuztra-checks`, never `thuztra`: on Linux, `thuztra` is the
Thuztra desktop app.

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
npx -y thuztra-checks@0.5.2 check returns.csv --tries 30 # from npm: runs the same PyPI version through uv
```

The npm packages `thuztra`, `thuztra-checks` and `thuztra-mcp` are launchers:
each runs one exact PyPI version through uv, from pypi.org only (any uv.toml
or `UV_INDEX_URL` in your folder or shell is ignored). They never install a
`thuztra` command, because that is the Thuztra desktop app's.

## 60-second example

A complete script: save it as `example.py` and run `python example.py` after
`pip install thuztra`. A test runs this exact block.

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
thuztra-checks check returns.csv --tries 30 --json   # schemas/check-output.v1.json
```

`python -m thuztra check ...` runs the same command. The command is named
`thuztra-checks` because `thuztra` is the Thuztra desktop app's command on
Linux.

`returns.csv` holds one column of per-period returns (an optional date
column first and an optional header row are fine). `trials.csv` holds one
column per trial.

## Check a QuantConnect or LEAN backtest

Run the checks as the next step after a backtest on QuantConnect or on the
open-source LEAN engine. Give the backtest's result file and the number of
variants you tried:

```bash
thuztra-checks check --from-lean backtests/2026-01-01_00-00-00/123.json --tries 30
```

- The file is the full result `<id>.json`. A local `lean backtest` writes it
  in the project's `backtests/<timestamp>/` folder. Do not use the other
  `.json` files there: their equity curve is resampled or missing. A result
  JSON downloaded from QuantConnect Cloud should work too if it holds the
  same `charts` section; if it does not, the command says which part is
  missing.
- The checks use one return per day: the last value of the "Strategy Equity"
  chart in each UTC day. A Saturday or Sunday with no change in equity is
  left out.
- The result file does not record how many variants you tried, so `--tries`
  is still required.
- The file is only read as JSON. Nothing in it is run, and nothing is sent
  over the network.
- In Python: `from thuztra.lean import returns_from_lean`. The MCP server's
  `check_returns` tool takes the same file as `lean_result_json_path`.

This tool is not made by or affiliated with QuantConnect. "QuantConnect" and
"LEAN" only name the file format it reads.

## MCP server

The same checks as tools for coding agents (Claude Code, Codex, Gemini CLI,
Cursor and other MCP clients), over stdio:

```bash
uvx thuztra-mcp                      # the thuztra-mcp package pins thuztra[mcp]
npx -y thuztra-mcp@0.5.2             # from npm (needs Node and uv); pin the version in MCP configs
pip install 'thuztra[mcp]' && thuztra-checks mcp      # or, in your own venv
```

Claude Code plugin (the MCP server plus a skill that says when and how to
use the checks), from this repo. It lives in `plugins/thuztra-checks/` and
starts the server with `uv run` from a lock that pins every package by hash.
It needs uv 0.6.12 or newer and Python 3.12 or newer, on Linux, Windows or an
Apple silicon Mac; see [its README](plugins/thuztra-checks/README.md). uv's
setup steps are at https://docs.astral.sh/uv/getting-started/installation/.
The first start downloads about 60 MB from PyPI; if `/mcp` shows that the
server failed on that start, start Claude Code once with a longer limit, for
example `MCP_TIMEOUT=120000 claude`.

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

Agent clients that follow the [Agent Plugins](https://github.com/agentplugins/agent-plugins-spec)
spec install this repo from the root `plugin.json`: the MCP server comes from
`mcp.json` (the same hash-pinned `uv run` command as the Claude Code plugin)
and the skill from `skills/`.

Grok Build (Cursor) reads `.cursor-plugin/marketplace.json`, which points at
`.cursor-plugin/plugin.json`: the same command and the plugin's skill, with the
`${CURSOR_PLUGIN_ROOT}` placeholder it expands.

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

Gemini CLI, as an extension (the server and the skill, from this repo; needs uv
0.6.12 or newer and Python 3.12 or newer, on Linux, Windows or an Apple silicon
Mac):

```bash
gemini extensions install https://github.com/thuztra/thuztra-checks
```

Or the server alone (`.gemini/settings.json`):

```json
{ "mcpServers": { "thuztra": { "command": "uvx", "args": ["thuztra-mcp"] } } }
```

Four tools:

- `check_returns`: runs the six checks of the report on per-period returns
  (inline `returns`, or `returns_csv_path`), with `tries` and an optional
  `trials_matrix_csv_path`. Each check comes back on its own: value, cutoff,
  status (pass, fail or not run), reason and source. There is no overall
  result. `isError` is set only when the input could not be used, never
  because a check failed. Every result states that the trial count is
  self-reported and ends with https://thuztra.com/?ref=mcp.
- `list_checks`: what each check of `check_returns` computes, what it needs
  and its source. It runs nothing.
- `check_parameter_stability`: the parameter-stability scan on an inline
  `grid` of points (`params`, one number per parameter, and `metric`,
  higher is better), with an optional `tolerance` (default 0.10). It comes
  back like a check: value (the share of the best point's neighbours within
  the tolerance), cutoff 0.5, status, reason and source. It is a heuristic,
  not a published test.
- `make_splits`: walk-forward or purged k-fold train/test splits with an
  embargo, from integers only (`method`, `n`, and the sizes). Each fold
  comes back as 0-based index ranges (start and end both included, with a
  count), never as full index lists. It runs no check.

`list_checks` lists only the six checks of `check_returns`; the other two
tools describe themselves.

Files: the server reads only regular `.csv` files inside the project folder.
The project folder is the roots your MCP client sends; if the client sends
none, it is the folder the server was started in (never `/`, your home
folder or a folder above it). Paths must be absolute. Symlinks that lead outside the folder,
pipes, devices and Windows network or device paths are refused, all with
the same message, which never repeats the path or the file's content.

Limits: files up to 32 MiB and 100,000 rows; a trial matrix up to 256
columns and 2,000,000 cells; up to 100,000 inline returns; each return
between -100 and 100; `tries` a whole number from 1 to 1,000,000,000. The
bootstrap size, partitions and seed are not exposed (library defaults).
`make_splits`: `n` up to 100,000 and at most 100 folds (more is refused with
the fix, never cut short). `check_parameter_stability`: up to 10,000 grid
points, 1 to 4 parameters and a dense grid of up to 1,000,000 cells (the
product of the number of distinct values of each parameter). One call runs
at a time.

Telemetry: the server makes no network calls and sends nothing unless you
configure OpenTelemetry yourself. The MCP SDK depends on `opentelemetry-api`,
which does nothing until an OpenTelemetry SDK and exporter are installed and
set up; then its spans can carry tool arguments such as file paths.

## The checks

The table of checks, functions and papers is under
["What is covered"](#what-is-covered) at the top.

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
