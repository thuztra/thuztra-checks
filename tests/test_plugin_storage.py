# SPDX-License-Identifier: Apache-2.0
"""The plugin README's Storage and Retention claims: the MCP server writes
none of your data to disk.

The server runs over real stdio, as the plugin starts it (server.py's
main() after its read-only environment check: build_server with
CLAUDE_PROJECT_DIR), and answers a real check_returns call that reads two
CSV files from the project folder. Two independent layers must stay empty:

1. Snapshot: every file and folder under the places the server could write
   to without asking (the working folder and project root, HOME, TMPDIR)
   is the same afterwards: no new, changed or removed entry, and no folder
   whose modified time moved (a temp file written and then deleted).
2. Audit hook in the server process: no file opened for writing, no folder
   made, nothing renamed, removed, linked or truncated, no temp file and no
   SQLite database, anywhere on disk. The one exception is Python's own
   bytecode cache (__pycache__/*.pyc) of package code outside those places:
   package files, like uv's cache, which the README names.
"""
import hashlib
import os
import re
import subprocess
import sys

import pytest

if os.environ.get("THUZTRA_REQUIRE_MCP") != "1":
    pytest.importorskip("mcp")

from test_mcp_stdio import StdioServer, _handshake, _returns  # noqa: E402

_SERVE_AUDITED = r"""
import os, sys
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
EVENTS = {"os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.link", "os.symlink",
          "os.truncate", "tempfile.mkstemp", "tempfile.mkdtemp", "sqlite3.connect",
          "shutil.copyfile", "shutil.copytree", "shutil.move", "shutil.rmtree"}
def hook(event, args):
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & WRITE_FLAGS)
        if writes and isinstance(path, int):  # an fd opened elsewhere: a disk file only if regular
            import stat
            try:
                writes = stat.S_ISREG(os.fstat(path).st_mode)
            except OSError:
                pass
            if not writes:
                sys.stderr.write(f"NON-DISK open fd {path} {mode!r}\n")
        if writes:
            sys.stderr.write(f"DISK-WRITE open {path!r} {mode!r} {flags!r}\n")
    elif event in EVENTS:
        sys.stderr.write(f"DISK-WRITE {event} {args!r}\n")
sys.addaudithook(hook)
from thuztra.mcp_server import build_server
build_server(os.environ.get("CLAUDE_PROJECT_DIR") or None).run("stdio")
"""
# Bytecode cache of package code, written by the import system (package files).
_PYC = re.compile(r"[\\/]__pycache__[\\/][^\\/]+\.pyc(\.\d+)?'")


class _Server(StdioServer):
    """StdioServer with an exact environment (StdioServer inherits ours)."""

    def __init__(self, argv, cwd, env):  # noqa: D107
        import queue
        import threading
        self.proc = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, env=env)
        self.lines = queue.Queue()
        self.raw = []
        threading.Thread(target=self._pump, daemon=True).start()
        self.stderr = b""


def _snapshot(folders):
    out = {}
    for top in folders:
        for here, dirs, files in os.walk(top):
            out[here] = ("dir", os.stat(here).st_mtime_ns)
            for name in files + [d for d in dirs if os.path.islink(os.path.join(here, d))]:
                p = os.path.join(here, name)
                st = os.lstat(p)
                digest = "" if os.path.islink(p) else hashlib.sha256(open(p, "rb").read()).hexdigest()
                out[p] = ("file", st.st_size, st.st_mtime_ns, digest)
    return out


def _disk_writes(stderr: bytes, watched) -> list[str]:
    lines = [ln for ln in stderr.decode("utf-8", "replace").splitlines() if ln.startswith("DISK-WRITE")]
    return [ln for ln in lines if not (_PYC.search(ln) and not any(w in ln for w in watched))]


def test_stdio_check_writes_nothing(tmp_path):
    home, tmpdir, root = tmp_path / "home", tmp_path / "tmp", tmp_path / "project"
    for p in (home, tmpdir, root):
        p.mkdir()
    x = _returns()
    (root / "returns.csv").write_text("".join(f"{v:.8f}\n" for v in x), encoding="utf-8")
    (root / "trials.csv").write_text("".join(f"{v:.8f},{v * 0.9:.8f},{-v:.8f}\n" for v in x),
                                     encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("XDG_", "MPL", "PYTHONSTARTUP", "TMP", "TEMP"))}
    env.update(HOME=str(home), USERPROFILE=str(home), TMPDIR=str(tmpdir), TEMP=str(tmpdir),
               TMP=str(tmpdir), CLAUDE_PROJECT_DIR=str(root), PYTHONUNBUFFERED="1")
    watched = [str(home), str(tmpdir), str(root)]
    before = _snapshot(watched)

    srv = _Server([sys.executable, "-c", _SERVE_AUDITED], cwd=root, env=env)
    try:
        _handshake(srv)
        srv.send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                  "params": {"name": "check_returns", "arguments": {
                      "returns_csv_path": str(root / "returns.csv"), "tries": 3,
                      "trials_matrix_csv_path": str(root / "trials.csv")}}})
        res = srv.wait_for(2)["result"]
        assert res.get("isError") in (None, False), res
        assert res["structuredContent"]["checks"]  # the CSV was read and checked
        srv.send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                  "params": {"name": "list_checks", "arguments": {}}})
        assert srv.wait_for(3)["result"].get("isError") in (None, False)
    finally:
        srv.close()

    after = _snapshot(watched)
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    assert changed == [], f"the server changed files or folders: {changed}"
    writes = _disk_writes(srv.stderr, watched)
    assert writes == [], "\n".join(writes[:20])
