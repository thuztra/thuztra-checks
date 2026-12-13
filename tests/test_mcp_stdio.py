# SPDX-License-Identifier: Apache-2.0
"""The MCP server over real stdio, in a subprocess (classes 10 and 14)."""
import json
import os
import queue
import subprocess
import sys
import threading

import numpy as np
import pytest
from mcp_util import MCP_LINK, strict_loads  # noqa: F401  (skips without the extra)

PROTOCOL = "2025-06-18"


class StdioServer:
    def __init__(self, argv, cwd):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        self.lines: queue.Queue = queue.Queue()
        self.raw: list[bytes] = []
        threading.Thread(target=self._pump, daemon=True).start()
        self.stderr = b""

    def _pump(self):
        for line in self.proc.stdout:
            self.raw.append(line)
            self.lines.put(line)

    def send(self, msg):
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()

    def wait_for(self, msg_id, timeout=120):
        while True:
            line = self.lines.get(timeout=timeout)
            msg = strict_loads(line.decode("utf-8"))
            if msg.get("id") == msg_id:
                return msg

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.stderr = self.proc.stderr.read()


def _handshake(srv):
    srv.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": PROTOCOL, "capabilities": {},
                         "clientInfo": {"name": "test", "version": "0"}}})
    init = srv.wait_for(1)
    assert "result" in init, init
    srv.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    return init


def _returns():
    return [float(v) for v in np.random.default_rng(3).normal(0.001, 0.01, 300)]


def _assert_all_stdout_is_jsonrpc(srv):
    assert srv.raw, "no output"
    for line in srv.raw:
        msg = strict_loads(line.decode("utf-8"))
        assert msg.get("jsonrpc") == "2.0", line[:200]


# 10 -----------------------------------------------------------------------
def test_mcp_stdio_roundtrip_strict_json(tmp_path):
    srv = StdioServer([sys.executable, "-m", "thuztra", "mcp"], cwd=tmp_path)
    try:
        _handshake(srv)
        srv.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = srv.wait_for(2)["result"]["tools"]
        assert sorted(t["name"] for t in tools) == ["check_parameter_stability", "check_returns", "list_checks", "make_splits"]
        srv.send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                  "params": {"name": "check_returns",
                             "arguments": {"returns": _returns(), "tries": 3}}})
        res = srv.wait_for(3)["result"]
        assert res.get("isError") in (None, False)
        checks = res["structuredContent"]["checks"]
        not_run = [c for c in checks if c["status"] == "not run"]
        assert not_run and all(c["value"] is None for c in not_run)
        mintrl = next(c for c in checks if c["name"] == "Minimum Track Record Length")
        assert mintrl["cutoff"] == 300  # MinTRL compares with the observations given
        assert res["content"][0]["text"].rstrip("\n").splitlines()[-1] == MCP_LINK
        srv.send({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                  "params": {"name": "check_returns",
                             "arguments": {"returns": "nope", "tries": 3}}})
        assert srv.wait_for(4)["result"]["isError"] is True
    finally:
        srv.close()
    _assert_all_stdout_is_jsonrpc(srv)


# 14 -----------------------------------------------------------------------
_NOISY = r"""
import os, sys, warnings
import thuztra.mcp_server as m
real = m.run_checks
def noisy(*a, **k):
    print("PRINTED-TO-STDOUT")
    sys.stdout.write("WRITTEN-TO-STDOUT\n"); sys.stdout.flush()
    os.write(1, b"RAW-FD1-WRITE\n")
    warnings.warn("a warning from a tool path")
    return real(*a, **k)
m.run_checks = noisy
sys.exit(m.main())
"""


@pytest.mark.skipif(sys.platform == "win32", reason="fd diversion test is POSIX-only")
def test_mcp_stdout_stays_jsonrpc(tmp_path):
    srv = StdioServer([sys.executable, "-c", _NOISY], cwd=tmp_path)
    try:
        _handshake(srv)
        srv.send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                  "params": {"name": "check_returns",
                             "arguments": {"returns": _returns(), "tries": 3}}})
        res = srv.wait_for(2)["result"]
        assert res.get("isError") in (None, False)
    finally:
        srv.close()
    _assert_all_stdout_is_jsonrpc(srv)
    assert b"PRINTED-TO-STDOUT" in srv.stderr and b"RAW-FD1-WRITE" in srv.stderr
