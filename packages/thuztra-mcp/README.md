<!-- SPDX-License-Identifier: Apache-2.0 -->
# thuztra-mcp

<!-- mcp-name: io.github.thuztra/thuztra-checks -->

The MCP server for [thuztra](https://pypi.org/project/thuztra/), the open
overfitting checks for trading-strategy backtests. This package only adds
the `thuztra-mcp` command; the code is in `thuztra` (installed with its
`mcp` extra, same version).

```bash
uvx thuztra-mcp                                     # needs uv
pipx install thuztra-mcp                            # without uv; then run: thuztra-mcp
```

Four tools: `check_returns` runs six published checks on per-period returns
and reports each one on its own (value, cutoff, pass / fail / not run,
source). `list_checks` lists what each check computes.
`check_parameter_stability` runs a heuristic scan on a parameter grid, and
`make_splits` gives walk-forward or purged k-fold train/test index ranges.
There is no overall result, and the trial count you pass is self-reported
and not verified.

Files are read only from the project folder (the client's MCP roots, or the
folder the server started in). Setup for Claude Code, Codex and Gemini CLI,
the limits and the full rules are in the main README:
https://github.com/thuztra/thuztra-checks#mcp-server

Apache License 2.0.
