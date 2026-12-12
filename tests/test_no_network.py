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
