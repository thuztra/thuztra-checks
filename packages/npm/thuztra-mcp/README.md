# thuztra-mcp

The MCP server for the open
[thuztra](https://pypi.org/project/thuztra/) overfitting checks for
trading-strategy backtests. This npm package runs the
[thuztra-mcp](https://pypi.org/project/thuztra-mcp/) Python package (same
version) over stdio, through [uv](https://docs.astral.sh/uv/), which you need
installed.

```json
{ "mcpServers": { "thuztra": { "command": "npx", "args": ["-y", "thuztra-mcp@0.4.0"] } } }
```

Pin the version as above, so your agent never starts a release you have not
chosen. Four tools: `check_returns` runs six published checks on per-period
returns and reports each one on its own; `list_checks` lists what each check
computes; `check_parameter_stability` runs a heuristic scan on a parameter
grid; `make_splits` gives walk-forward or purged k-fold train/test index
ranges. There is no overall result, and the trial count you pass is
self-reported and not verified.

Without npm: `uvx thuztra-mcp`. Documentation:
https://github.com/thuztra/thuztra-checks#mcp-server

Apache License 2.0.
