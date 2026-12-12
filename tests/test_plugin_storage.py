# SPDX-License-Identifier: Apache-2.0
"""The plugin README's Storage and Retention claims: the MCP server writes
none of your data to disk.

The server runs over real stdio and answers a real check_returns call that
reads two CSV files from the project folder. It starts with the call that
server.py's main() makes after its environment check,
build_server(CLAUDE_PROJECT_DIR).run("stdio"). The check itself is left
out: it refuses every environment but the plugin's own uv one, and it only
reads. Two independent layers must stay empty:

1. Snapshot: every file and folder under the places the server could write
   to without asking (the working folder and project root, HOME, TMPDIR)
   is the same afterwards: no new, changed or removed entry, and no folder
   whose modified time moved (a temp file written and then deleted).
2. Audit hook in the server process: every write event (a file opened for
   writing, by path or by file descriptor, a folder made, a rename, remove,
   link, truncate, chmod, utime, temp file, SQLite database or shutil copy)
   goes through ONE function, classify(), anywhere on disk. The one
   exception is Python's bytecode cache of package code (__pycache__ and the
   .pyc files in it) outside those places: package files, like uv's cache,
   which the README names. A file descriptor is resolved to its path first
   (/proc/self/fd on Linux, F_GETPATH on macOS); one that cannot be resolved
   is a write (fail closed).
"""
import os
import subprocess
import sys

import pytest

if os.environ.get("THUZTRA_REQUIRE_MCP") != "1":
    pytest.importorskip("mcp")

from test_mcp_stdio import StdioServer, _handshake, _returns  # noqa: E402

# The only rule for what counts as a write. The server's audit hook runs this
# source, and the unit tests below exec the same text.
_CLASSIFIER = r'''
import os, re, stat
try:
    import fcntl  # imported here, never inside the audit hook
except ImportError:
    fcntl = None
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
# event -> positions of the (path or fd) arguments it changes, and of its dir_fd arguments
PATH_ARGS = {
    "open": ((0,), ()), "os.mkdir": ((0,), (2,)), "os.rmdir": ((0,), (1,)),
    "os.remove": ((0,), (1,)), "os.rename": ((0, 1), (2, 3)), "os.link": ((1,), (3,)),
    "os.symlink": ((1,), (2,)), "os.truncate": ((0,), ()), "os.chmod": ((0,), (2,)),
    "os.chown": ((0,), (3,)), "os.utime": ((0,), (3,)), "tempfile.mkstemp": ((0,), ()),
    "tempfile.mkdtemp": ((0,), ()), "sqlite3.connect": ((0,), ()),
    "shutil.copyfile": ((1,), ()), "shutil.copytree": ((1,), ()), "shutil.move": ((0, 1), ()),
    "shutil.rmtree": ((0,), (1,)),
}
_PYC_FILE = re.compile(r"[\\/]__pycache__[\\/][^\\/]+\.pyc(\.\d+)?$")
_PYC_DIR = re.compile(r"[\\/]__pycache__$")


def fd_path(fd):
    """The path an open file descriptor points at, or None."""
    try:
        return os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        pass
    try:
        if fcntl is not None and hasattr(fcntl, "F_GETPATH"):
            return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0])
    except OSError:
        pass
    return None


def _inside(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def classify(event, args, watched):
    """None when ``event`` writes nothing outside package bytecode, else why."""
    spec = PATH_ARGS.get(event)
    if spec is None:
        return None
    args = list(args)
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else None
        writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & WRITE_FLAGS))
        if not writes:
            return None
    if event == "sqlite3.connect" and args and args[0] in (":memory:", "", b":memory:", b""):
        return None
    pos, dir_pos = spec
    dir_fds = [args[i] for i in dir_pos if i < len(args)]
    dir_fd = next((d for d in dir_fds if isinstance(d, int) and d >= 0), None)
    for i in pos:
        if i >= len(args) or args[i] is None:
            continue
        target = args[i]
        if isinstance(target, int):
            try:
                if not stat.S_ISREG(os.fstat(target).st_mode):
                    continue  # a pipe, socket or terminal: not the disk
            except OSError:
                pass
            path = fd_path(target)
            if path is None:
                return f"{event} fd {target}: path unknown"
        else:
            path = os.fsdecode(target)
            if dir_fd is not None and not os.path.isabs(path):
                base = fd_path(dir_fd)
                if base is None:
                    return f"{event} {path!r} relative to dir_fd {dir_fd}: path unknown"
                path = os.path.join(base, path)
        real = os.path.realpath(os.path.abspath(path))
        in_watched = any(_inside(real, w) for w in watched)
        if not in_watched and (_PYC_FILE.search(real) or _PYC_DIR.search(real)):
            continue  # package bytecode outside the watched folders
        return f"{event} {real!r}"
    return None
'''

_SERVE_AUDITED = _CLASSIFIER + r'''
import sys, threading
_WATCHED = [os.path.realpath(p) for p in os.environ["STORAGE_WATCHED"].split(os.pathsep)]
_tl = threading.local()  # per thread: skip only this hook's own nested events
def hook(event, args):
    if event not in PATH_ARGS or getattr(_tl, "busy", False):
        return
    _tl.busy = True
    try:
        why = classify(event, args, _WATCHED)
    finally:
        _tl.busy = False
    if why:
        sys.stderr.write(f"DISK-WRITE {why}\n")
sys.addaudithook(hook)
from thuztra.mcp_server import build_server
build_server(os.environ.get("CLAUDE_PROJECT_DIR") or None).run("stdio")
'''


def _classifier():
    ns = {}
    exec(compile(_CLASSIFIER, "<classifier>", "exec"), ns)
    return ns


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
    import hashlib
    out = {}
    for top in folders:
        for here, dirs, files in os.walk(top):
            out[here] = ("dir", os.stat(here).st_mtime_ns)
            for name in files + [d for d in dirs if os.path.islink(os.path.join(here, d))]:
                p = os.path.join(here, name)
                st = os.lstat(p)
                digest = ""
                if not os.path.islink(p):
                    with open(p, "rb") as f:
                        digest = hashlib.sha256(f.read()).hexdigest()
                out[p] = ("file", st.st_size, st.st_mtime_ns, digest)
    return out


def test_stdio_check_writes_nothing(tmp_path):
    home, tmpdir, root = tmp_path / "home", tmp_path / "tmp", tmp_path / "project"
    for p in (home, tmpdir, root):
        p.mkdir()
    x = _returns()
    (root / "returns.csv").write_text("".join(f"{v:.8f}\n" for v in x), encoding="utf-8")
    (root / "trials.csv").write_text("".join(f"{v:.8f},{v * 0.9:.8f},{-v:.8f}\n" for v in x),
                                     encoding="utf-8")
    watched = [str(home), str(tmpdir), str(root)]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("XDG_", "MPL", "PYTHONSTARTUP", "TMP", "TEMP"))}
    env.update(HOME=str(home), USERPROFILE=str(home), TMPDIR=str(tmpdir), TEMP=str(tmpdir),
               TMP=str(tmpdir), CLAUDE_PROJECT_DIR=str(root), PYTHONUNBUFFERED="1",
               STORAGE_WATCHED=os.pathsep.join(watched))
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
    writes = [ln for ln in srv.stderr.decode("utf-8", "replace").splitlines()
              if ln.startswith("DISK-WRITE")]
    # Both layers in one assert, so a failure shows what each one saw.
    assert (changed, writes) == ([], []), (
        f"snapshot (changed files or folders): {changed}\naudit hook: {writes[:20]}")


# The classifier itself, in this process, on the cases that matter ------------
def test_classifier_resolves_a_file_descriptor_to_its_path(tmp_path):
    c = _classifier()
    watched = [str(tmp_path / "watched")]
    (tmp_path / "watched").mkdir()
    pyc = tmp_path / "pkg" / "__pycache__"
    pyc.mkdir(parents=True)
    # The import system's two-step .pyc write: os.open(path) then FileIO(fd, "wb").
    fd = os.open(pyc / "m.cpython-312.pyc.12345", os.O_CREAT | os.O_WRONLY)
    try:
        assert c["classify"]("open", (str(pyc / "m.cpython-312.pyc.12345"), None, 524865), watched) is None
        if c["fd_path"](fd) is not None:
            assert c["classify"]("open", (fd, "wb", 524865), watched) is None
    finally:
        os.close(fd)
    # The same two steps for a data file: both are writes.
    data = tmp_path / "watched" / "log.txt"
    fd = os.open(data, os.O_CREAT | os.O_WRONLY)
    try:
        assert "log.txt" in c["classify"]("open", (str(data), None, 524865), watched)
        assert c["classify"]("open", (fd, "wb", 524865), watched)  # path, or "path unknown"
    finally:
        os.close(fd)
    # A .pyc INSIDE a watched folder is not excused.
    inside = tmp_path / "watched" / "__pycache__" / "x.cpython-312.pyc"
    assert c["classify"]("open", (str(inside), "wb", 0), watched)
    # Reads, pipes and in-memory SQLite are not writes.
    assert c["classify"]("open", (str(data), "r", os.O_RDONLY), watched) is None
    r, w = os.pipe()
    try:
        assert c["classify"]("open", (w, "wb", 524865), watched) is None
    finally:
        os.close(r)
        os.close(w)
    assert c["classify"]("sqlite3.connect", (":memory:",), watched) is None
    assert c["classify"]("sqlite3.connect", (str(tmp_path / "x.db"),), watched)
    assert c["classify"]("os.rename", (str(pyc / "a.pyc.1"), str(pyc / "a.pyc"), -1, -1), watched) is None
    assert c["classify"]("os.rename", (str(pyc / "a.pyc.1"), str(tmp_path / "a.txt"), -1, -1), watched)
