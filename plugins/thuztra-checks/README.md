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

The checks are the open-source `thuztra` Python package (Apache-2.0). Its
source is in this plugin's repository on GitHub.

## What it needs

- Astral's Python project manager, version 0.6.12 or newer. This plugin's
  repository on GitHub has the setup steps.
- Python 3.12 or newer on the computer. The plugin never fetches a Python.
- Linux, Windows or an Apple silicon Mac. Intel Macs are not supported: a
  package the MCP SDK needs (`cryptography`) has no Intel Mac build.

On the first start, the launcher fetches about 60 MB of pinned packages from
the Python Package Index into its cache on your computer, so it needs a
network connection. On a slow connection this can take longer than Claude
Code's 30-second limit for starting an MCP server. If the server failed on
the first start, start Claude Code once with a longer MCP start-up time
limit. Later starts use the cache and take a few seconds.

## Example prompts

- "Is my backtest overfit? The daily returns are in my returns file in the
  results folder, and I tried about 40 parameter sets."
- "What is the deflated Sharpe ratio of the strategy in my backtest returns
  file, given 12 variants tried?"
- "Run PBO and White's Reality Check on my trials file, one column per
  variant, and explain each result."

## What it runs

Claude Code starts the MCP server on your computer, with Astral's Python
project manager, from the plugin's own launcher project:

- A lock file in the plugin pins every package by version and SHA-256 hash.
  The launcher uses exactly those files, and only prebuilt wheels: it builds
  nothing from source. It ignores the user's own package-index settings and
  never fetches a Python.
- Before the server starts, the plugin's launcher script checks that the
  packages in place are the ones the lock pins, and that no folder on the
  Python search path can load other code in their place. If not, it refuses
  to start and says why. Then it starts the server.
- The lock is made by a script in the repository, only from files that this
  repository's own release workflow built and published.

## Privacy Policy

This section covers the thuztra-checks plugin: its MCP server and its skill.
The Thuztra privacy policy, on the Thuztra website, covers all Thuztra
products.

**Data collection.** The plugin collects no personal data. The MCP server
runs on your computer. It reads only the CSV files that a tool call
names, and only when they are inside the folders Claude Code shares with
the server (its roots) or, when it shares none, inside the project folder.
It also accepts numbers that Claude passes in the tool call itself. It reads
no other files.

**Use.** The server uses those numbers only to compute the checks. It
returns the result to Claude Code on your computer over stdio (standard
input and output), not over a network.

**Storage.** The server writes none of your data to disk: no files, logs or
copies. When the server stops, the data is gone from it. The launcher keeps
the fetched packages in its own cache on your computer and builds a temporary
environment there for each start; these hold package files, not your data.

**Third-party sharing.** The server makes no network calls and sends no
telemetry. A test in the repository runs the server over stdio with every
network call blocked. The launcher fetches the pinned packages from the
Python Package Index's file host on the first start, again after each plugin
update that changes the lock, and after its cache is cleared. Like any fetch
by the launcher, the request carries the launcher's User-Agent, which names
the launcher and Python versions, the operating system and its version, the
CPU type and the C library. The Python Package Index sees these fetches and
the IP address they come from. The Python Package Index's privacy policy
applies to them. The plugin's environment has no OpenTelemetry SDK, so the
MCP SDK's `opentelemetry-api` exports nothing.
What Claude does with a result after the server returns it is covered by
Anthropic's terms, not by this plugin.

**Retention.** The plugin keeps none of your data, so it retains none.

**Contact.** The contact details are in the Thuztra privacy policy, on the
Thuztra website.

## License

Apache-2.0. See `LICENSE`.
