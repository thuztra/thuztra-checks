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


def test_src_never_imports_network_modules():
    hits = []
    for path in sorted(SRC.rglob("*.py")):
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
                if n.split(".")[0] in BANNED_MODULES:
                    hits.append((path.name, node.lineno, n))
    assert hits == []
