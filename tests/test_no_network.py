# SPDX-License-Identifier: Apache-2.0
"""Class check: no network access, no telemetry."""
import ast
import subprocess
import sys

from conftest import SRC

BANNED_MODULES = {"socket", "urllib", "urllib3", "http", "requests", "httpx", "aiohttp",
                  "ftplib", "smtplib", "ssl", "subprocess", "importlib", "webbrowser"}

_PROBE = r"""
import socket, pkgutil, sys
def _no(*a, **k):
    raise RuntimeError("network access attempted")
socket.socket = _no
socket.create_connection = _no
socket.getaddrinfo = _no
assert not any(m == "thuztra" or m.startswith("thuztra.") for m in sys.modules)
import thuztra
names = [m.name for m in pkgutil.walk_packages(thuztra.__path__, "thuztra.")]
assert len(names) >= 10, names
for name in names:
    if name == "thuztra.__main__":
        continue
    __import__(name)
import numpy as np
rng = np.random.default_rng(0)
thuztra.check_report(rng.normal(0.001, 0.01, 300), 5,
                     trial_matrix=rng.normal(0, 0.01, (300, 4)), n_boot=200)
print("imported", len(names))
"""


def test_import_and_run_with_socket_blocked():
    proc = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True,
                          timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("imported")


# One exemption: `thuztra-checks doctor` runs `uv --version` to report the
# uv version. test_doctor_only_spawns_uv_version pins that call's shape.
SUBPROCESS_ALLOWED = {"doctor.py": {"subprocess"}}


def test_src_never_imports_network_modules():
    hits = []
    for path in sorted(SRC.rglob("*.py")):
        allowed = SUBPROCESS_ALLOWED.get(path.name, set())
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            elif isinstance(node, ast.Name) and node.id == "__import__":
                hits.append((path.name, node.lineno, "__import__"))
            for n in names:
                if n.split(".")[0] in BANNED_MODULES and n not in allowed:
                    hits.append((path.name, node.lineno, n))
    assert hits == []


def test_doctor_only_spawns_uv_version():
    """The one process doctor starts: [<uv on PATH>, "--version"], no shell, a timeout."""
    tree = ast.parse((SRC / "doctor.py").read_text(encoding="utf-8"))
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name) and n.value.id == "subprocess"]
    assert {u.attr for u in uses} == {"run", "DEVNULL", "TimeoutExpired"}, [u.attr for u in uses]
    assert [u.attr for u in uses].count("run") == 1
    (run,) = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == "run"]
    argv = run.args[0]
    assert isinstance(argv, ast.List) and len(argv.elts) == 2
    assert isinstance(argv.elts[0], ast.Name) and argv.elts[0].id == "uv"
    assert isinstance(argv.elts[1], ast.Constant) and argv.elts[1].value == "--version"
    kw = {k.arg: k.value for k in run.keywords}
    assert "shell" not in kw and "timeout" in kw
    assert isinstance(kw.get("stdin"), ast.Attribute) and kw["stdin"].attr == "DEVNULL"


# The MCP server itself, over real stdio, with every network call refused by
# an audit hook. This covers the MCP SDK path (httpx2, starlette, uvicorn,
# opentelemetry, cryptography are imported at run time), which the import
# probe above does not start.
_SERVE_OFFLINE = r"""
import sys
NET = {"socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg",
       "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
       "socket.getnameinfo", "http.client.connect", "urllib.Request"}
def hook(event, args):
    if event in NET:
        sys.stderr.write(f"NETWORK-CALL {event} {args!r}\n")
        raise RuntimeError("network access attempted")
sys.addaudithook(hook)
from thuztra.mcp_server import build_server
build_server(None).run("stdio")
"""


def test_stdio_server_makes_no_network_calls(tmp_path):
    import os
    if os.environ.get("THUZTRA_REQUIRE_MCP") != "1":
        import pytest
        pytest.importorskip("mcp")
    from test_mcp_stdio import StdioServer, _handshake, _returns
    srv = StdioServer([sys.executable, "-c", _SERVE_OFFLINE], cwd=tmp_path)
    try:
        _handshake(srv)
        srv.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert len(srv.wait_for(2)["result"]["tools"]) == 4
        srv.send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                  "params": {"name": "check_returns", "arguments": {"returns": _returns(), "tries": 3}}})
        assert srv.wait_for(3)["result"].get("isError") in (None, False)
        srv.send({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                  "params": {"name": "list_checks", "arguments": {}}})
        assert srv.wait_for(4)["result"].get("isError") in (None, False)
        srv.send({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                  "params": {"name": "make_splits", "arguments": {
                      "method": "purged_kfold", "n": 1000, "embargo": 5}}})
        assert srv.wait_for(5)["result"].get("isError") in (None, False)
        srv.send({"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                  "params": {"name": "check_parameter_stability", "arguments": {"grid": [
                      {"params": [a], "metric": 1.0 - 0.01 * abs(a - 5)} for a in range(10)]}}})
        assert srv.wait_for(6)["result"].get("isError") in (None, False)
    finally:
        srv.close()
    assert b"NETWORK-CALL" not in srv.stderr, srv.stderr[-2000:]
