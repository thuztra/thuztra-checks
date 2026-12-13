# thuztra-checks plugin for Claude Code

Published overfitting checks for trading-strategy backtests: Probabilistic
Sharpe Ratio, Deflated Sharpe Ratio, Minimum Track Record Length, PBO, a
block-bootstrap luck check and White's Reality Check. Each check is reported
on its own, with its value, cutoff and source paper. There is no overall
grade. The trial count is self-reported and not verified. The checks test a
backtest; no check can promise that a strategy will make money.

The plugin adds an MCP server with four read-only tools and a skill that
tells Claude when to use them:

- `check_returns` runs the published checks on a returns file.
- `list_checks` describes the checks and their source papers.
- `check_parameter_stability` scans a parameter grid for an isolated peak
  (a heuristic, not a published test).
- `make_splits` makes train/test index ranges with an optional embargo. It
  runs no check.

The checks are the open-source `thuztra` package (Apache-2.0):
https://github.com/thuztra/thuztra-checks

## Install

```
/plugin install thuztra-checks --marketplace thuztra/thuztra-checks
```

It needs:

- uv 0.6.12 or newer: https://docs.astral.sh/uv/getting-started/installation/
- Python 3.12 or newer on the machine (`uv python install 3.12` gives one).
  The plugin never downloads a Python.
- Linux, Windows or an Apple silicon Mac. Intel Macs are not supported: a
  package the MCP SDK needs (`cryptography`) has no Intel Mac build.

The first start downloads about 60 MB of packages from PyPI into uv's
cache, so it needs a network connection. On a slow connection this can take
longer than Claude Code's 30-second limit for starting an MCP server. If
`/mcp` shows that the server failed on the first start, start Claude Code
once with a longer limit, for example `MCP_TIMEOUT=120000 claude`. Later
starts use the cache and take a few seconds.

## Example prompts

- "Is my backtest overfit? The daily returns are in results/returns.csv and I
  tried about 40 parameter sets."
- "What is the deflated Sharpe ratio of the strategy in backtest.csv,
  given 12 variants tried?"
- "Run PBO and White's Reality Check on trials.csv, one column per variant,
  and explain each result."

## What it runs

Claude Code starts the server with this command (from `.mcp.json`):

```
uv run --directory ${CLAUDE_PLUGIN_ROOT} --project ${CLAUDE_PLUGIN_ROOT} --frozen --isolated --no-dev --no-build --no-config --no-python-downloads ${CLAUDE_PLUGIN_ROOT}/server.py
```

- `uv.lock` pins every package by version and sha256, and `--frozen` makes
  uv install exactly those files. `--no-build` means only prebuilt wheels
  are used. `--no-config` means uv ignores `uv.toml` files and index
  settings.
- `server.py` checks that the installed packages are the ones `uv.lock`
  pins, and that nothing from `PYTHONPATH` can load in their place. If not,
  it refuses to start and says why. Then it starts the server.
- The lock is made by `scripts/plugin_lock.py` in the repository, only from
  files that this repository's own release workflow built and published.

## Privacy Policy

This section covers the thuztra-checks plugin: its MCP server and its skill.
The policy for all Thuztra products is at https://thuztra.com/privacy.

**Data collection.** The plugin collects no personal data. The MCP server
runs on your computer. It reads only the `.csv` files that a tool call
names, and only when they are inside the folders Claude Code shares with
the server (its roots) or, when it shares none, inside the project folder.
It also accepts numbers that Claude passes in the tool call itself. It reads
no other files.

**Use.** The server uses those numbers only to compute the checks. It
returns the result to Claude Code on your computer over stdio (standard
input and output), not over a network.

**Storage.** The server writes none of your data to disk: no files, logs or
copies. When the server stops, the data is gone from it. uv keeps the
downloaded packages in its own cache on your computer and builds a temporary
environment there for each start; these hold package files, not your data.

**Third-party sharing.** The server makes no network calls and sends no
telemetry. A test runs the server over stdio with every network call
blocked (`tests/test_no_network.py`). uv downloads the pinned packages from
PyPI (files.pythonhosted.org) on the first start, again after each plugin
update that changes the lock, and after its cache is cleared. Like any uv
download, the request carries uv's User-Agent, which names the uv and Python
versions, the operating system and its version, the CPU type and the C
library. PyPI sees these downloads and the IP address they come from.
PyPI's privacy policy applies to them. The plugin's environment has no
OpenTelemetry SDK, so the MCP SDK's `opentelemetry-api` exports nothing.
What Claude does with a result after the server returns it is covered by
Anthropic's terms, not by this plugin.

**Retention.** The plugin keeps none of your data, so it retains none.

**Contact.** See https://thuztra.com/privacy.

## License

Apache-2.0. See `LICENSE`.
