# SPDX-License-Identifier: Apache-2.0
"""Helpers for the MCP server tests.

The MCP tests skip when the ``mcp`` extra is not installed, except when
THUZTRA_REQUIRE_MCP=1 (set in CI's full job), where a missing SDK fails.
"""
import json
import os
import re
from pathlib import Path

import pytest

if os.environ.get("THUZTRA_REQUIRE_MCP") == "1":
    import mcp  # noqa: F401  (fail loudly in CI)
else:
    pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp import Client  # noqa: E402
from mcp_types import ListRootsResult, Root  # noqa: E402

from thuztra import mcp_server  # noqa: E402

CANARY = "CANARYzq7x"

# Words a tool description or result must never use: claims the checks
# cannot back. Kept in tests so src/ never contains them.
CLAIM_RE = re.compile(r"\b(prove[sn]?|proving|guarantee\w*|validat\w*|detect\w*|safe\w*|"
                      r"profitab\w*|robust\w*)\b", re.IGNORECASE)

REPORT_KEYS = ["thuztra_version", "note", "trial_count", "trial_count_note", "observations",
               "trial_matrix_columns", "checks", "link"]
CHECK_KEYS = ["name", "status", "value", "cutoff", "direction", "reason", "source",
              "lesson_slug"]
MCP_LINK = "https://thuztra.com/?ref=mcp"


def strict_loads(text: str):
    def _bad(token):
        raise ValueError(f"non-standard JSON constant {token}")
    return json.loads(text, parse_constant=_bad)


def session(coro_fn, *, launch_dir=None, roots=None, server=None, mode="legacy"):
    """Run ``coro_fn(client)`` against an in-process server (legacy handshake by default)."""
    srv = server if server is not None else mcp_server.build_server(
        None if launch_dir is None else str(launch_dir))

    async def list_roots(_ctx):
        return ListRootsResult(roots=[Root(uri=u) for u in roots])

    async def go():
        async with Client(srv, mode=mode,
                          list_roots_callback=list_roots if roots is not None else None) as c:
            return await coro_fn(c)

    return anyio.run(go)


def call(name, args, **kw):
    async def one(c):
        return await c.call_tool(name, args)
    return session(one, **kw)


def wire(result) -> str:
    """The result as it crosses the wire (JSON, by alias)."""
    return result.model_dump_json(by_alias=True, exclude_none=True)


def text_of(result) -> str:
    return "".join(b.text for b in result.content if getattr(b, "type", "") == "text")


def root_uri(path) -> str:
    return Path(path).resolve().as_uri()


def write_returns(path, values, header="ret"):
    lines = ([header] if header else []) + [f"{v:.6f}" for v in values]
    Path(path).write_text("\n".join(lines) + "\n")


def write_matrix(path, m):
    Path(path).write_text("\n".join(",".join(f"{v:.6f}" for v in row) for row in m) + "\n")
