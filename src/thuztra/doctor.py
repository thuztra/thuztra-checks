# SPDX-License-Identifier: Apache-2.0
"""``thuztra-checks doctor``: what is installed, and the fix for each problem.

Reads versions only. The one process it starts is ``uv --version`` (no
shell, a timeout); tests/test_no_network.py pins that call. It never
touches the network and never reads input files.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys

from . import __version__

# The npm launchers need uv 0.8.4 or newer (--exclude-newer-package).
MIN_UV = (0, 8, 4)
UV_INSTALL = ("curl -LsSf https://astral.sh/uv/install.sh | sh  (Windows: "
              "powershell -c \"irm https://astral.sh/uv/install.ps1 | iex\")")


def _line(name: str, status: str, fix: str | None = None) -> str:
    text = f"{name}: {status}\n"
    return text + (f"    fix: {fix}\n" if fix else "")


def _has_mcp() -> bool:
    try:
        import mcp  # noqa: F401
    except ImportError:
        return False
    return True


def _mcp_line(has_mcp: bool) -> str:
    if not has_mcp:
        return _line("mcp", "not installed here (needed only for `thuztra-checks mcp`)",
                     "pip install 'thuztra[mcp]'  (or run the server with: uvx thuztra-mcp)")
    return _line("mcp", "installed; `thuztra-checks mcp` can run the MCP server")


def _uv_version() -> tuple[tuple[int, ...] | None, str]:
    """(version, shown) of the uv on PATH; version None when it is missing or unreadable."""
    uv = shutil.which("uv")
    if uv is None:
        return None, "missing"
    try:
        proc = subprocess.run([uv, "--version"], capture_output=True, text=True, timeout=10,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None, "unreadable"
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", proc.stdout)
    if proc.returncode != 0 or m is None:
        return None, "unreadable"
    return tuple(int(g) for g in m.groups()), ".".join(m.groups())


def _uv_line(version: tuple[int, ...] | None, shown: str) -> str:
    if shown == "missing":
        return _line("uv", "not found (needed for the uvx and npx routes)", UV_INSTALL)
    if version is None:
        return _line("uv", "found, but `uv --version` did not give a version",
                     f"reinstall uv: {UV_INSTALL}")
    if version < MIN_UV:
        return _line(f"uv {shown}", "older than 0.8.4, which uvx thuztra-mcp and the npx "
                     "launchers need", "uv self update")
    return _line(f"uv {shown}", "ok")


def _routes(uv_ok: bool, has_node: bool, has_mcp: bool) -> str:
    """Which MCP server command works on this machine. The npx launchers run
    the PyPI package through uv, so they need uv as well as Node."""
    works = []
    if uv_ok:
        works.append("uvx thuztra-mcp")
    if uv_ok and has_node:
        works.append("npx -y thuztra-mcp")
    if has_mcp:
        works.append("thuztra-checks mcp")
    if works:
        return _line("mcp server command", "works here: " + ", ".join(works))
    return _line("mcp server command", "none works here yet (uvx and npx both need uv)",
                 "pipx install thuztra-mcp, then use the command thuztra-mcp; or install uv: "
                 + UV_INSTALL)


def report() -> str:
    import numpy
    import scipy
    py = sys.version_info
    has_mcp = _has_mcp()
    uv_version, uv_shown = _uv_version()
    has_node = shutil.which("node") is not None
    out = [
        _line(f"python {py.major}.{py.minor}.{py.micro}", "ok (3.10 or newer is needed)"),
        _line(f"thuztra {__version__}", f"ok (numpy {numpy.__version__}, scipy {scipy.__version__})"),
        _mcp_line(has_mcp),
        _uv_line(uv_version, uv_shown),
        _line("node", "found" if has_node else "not found (needed only for the npx route)"),
        _routes(uv_version is not None and uv_version >= MIN_UV, has_node, has_mcp),
        "next: `thuztra-checks demo` runs the checks on bundled sample data.\n",
    ]
    return "".join(out)
