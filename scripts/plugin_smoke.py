#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Starts the Claude Code plugin's MCP server the way Claude Code does.

Reads the command from plugins/thuztra-checks/.mcp.json, puts a copy of the
plugin folder at a path with a space (read-only on POSIX), and runs it from a
hostile project folder: a uv.toml pointing at a dead index, a planted json.py
and thuztra/ package, dead UV_* index variables, a stray VIRTUAL_ENV, and a
cold uv cache.

  normal     the server starts, lists its tools, and checks a CSV in the
             project folder; the plugin copy gains no files. With
             --manifest cursor it runs the command of the Grok Build
             manifest, .cursor-plugin/plugin.json, instead.
  pythonpath PYTHONPATH holds a shadow thuztra: the server must refuse.
  workspace  the plugin sits in a parent uv workspace whose lock pins
             thuztra 0.2.0: the server must refuse.

Exit 0 when the case behaves as stated. Used by CI (plugin.yml plugin-run).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "plugins" / "thuztra-checks"
DEAD_INDEX = "http://127.0.0.1:9/simple"
START_LIMIT_S = 30  # Claude Code's default MCP start limit (MCP_TIMEOUT)


def command(plugin_root: Path, manifest: str = "claude") -> list[str]:
    """The start command, with the placeholder replaced as the client does.

    In the Claude Code plugin the root is the plugin folder itself; in the Grok
    Build one it is the repo root, two folders up."""
    if manifest == "cursor":
        source, placeholder = ROOT / ".cursor-plugin" / "plugin.json", "${CURSOR_PLUGIN_ROOT}/plugins/thuztra-checks"
    else:
        source, placeholder = PLUGIN / ".mcp.json", "${CLAUDE_PLUGIN_ROOT}"
    entry = json.loads(source.read_text(encoding="utf-8"))["mcpServers"]["thuztra-checks"]
    sub = lambda s: s.replace(placeholder, str(plugin_root))  # noqa: E731
    return [entry["command"], *[sub(a) for a in entry["args"]]]


def copy_plugin(dest: Path) -> Path:
    shutil.copytree(PLUGIN, dest)
    if os.name != "nt":
        for p in sorted(dest.rglob("*"), reverse=True) + [dest]:
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return dest


def make_writable(root: Path) -> None:
    for p in [root, *root.rglob("*")]:
        try:
            p.chmod(p.stat().st_mode | stat.S_IWUSR)
        except OSError:
            pass


def hostile_project(proj: Path) -> None:
    proj.mkdir(parents=True)
    (proj / "uv.toml").write_text(f'[[index]]\nurl = "{DEAD_INDEX}"\ndefault = true\n')
    (proj / "json.py").write_text("raise SystemExit('planted json.py imported')\n")
    (proj / "thuztra").mkdir()
    (proj / "thuztra" / "__init__.py").write_text("raise SystemExit('planted thuztra imported')\n")
    import random
    rng = random.Random(4)
    (proj / "returns.csv").write_text("".join(f"{rng.gauss(0.001, 0.01):.6f}\n" for _ in range(300)))


def base_env(tmp: Path, proj: Path, plugin_root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("UV_", "PYTHON", "VIRTUAL_ENV"))}
    env.update(UV_DEFAULT_INDEX=DEAD_INDEX, UV_INDEX_URL=DEAD_INDEX, UV_EXTRA_INDEX_URL=DEAD_INDEX,
               UV_CACHE_DIR=str(tmp / "uv cache"), VIRTUAL_ENV=str(tmp / "some other venv"),
               CLAUDE_PROJECT_DIR=str(proj), CLAUDE_PLUGIN_ROOT=str(plugin_root))
    # A managed Python found by `uv python install` lives outside UV_CACHE_DIR.
    if "UV_PYTHON_INSTALL_DIR" in os.environ:
        env["UV_PYTHON_INSTALL_DIR"] = os.environ["UV_PYTHON_INSTALL_DIR"]
    return env


class Server:
    def __init__(self, argv, cwd, env):
        self.proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def send(self, msg):
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()

    def wait_for(self, msg_id, timeout=300):
        while True:
            line = self.lines.get(timeout=timeout)
            if line is None:
                raise SystemExit(f"server exited: rc={self.proc.wait()} stderr={self.stderr()[-2000:]}")
            msg = json.loads(line)
            if msg.get("id") == msg_id:
                return msg

    def stderr(self):
        return self.proc.stderr.read().decode("utf-8", "replace") if self.proc.poll() is not None else ""

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


def case_normal(tmp: Path, manifest: str = "claude") -> None:
    plugin = copy_plugin(tmp / "plugin root")
    proj = tmp / "project"
    hostile_project(proj)
    before = files(plugin)
    env = base_env(tmp, proj, plugin)
    t0 = time.monotonic()
    srv = Server(command(plugin, manifest), proj, env)
    try:
        srv.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                             "clientInfo": {"name": "plugin-smoke", "version": "0"}}})
        init = srv.wait_for(1)
        started = time.monotonic() - t0
        assert init["result"]["serverInfo"]["name"] == "thuztra-checks", init
        srv.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        srv.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = sorted(t["name"] for t in srv.wait_for(2)["result"]["tools"])
        assert tools == ["check_parameter_stability", "check_returns", "list_checks", "make_splits"], tools
        srv.send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "check_returns",
            "arguments": {"returns_csv_path": str(proj / "returns.csv"), "tries": 3}}})
        res = srv.wait_for(3)["result"]
        assert not res.get("isError"), res
        assert res["structuredContent"]["thuztra_version"] == json.loads(
            (ROOT / "plugins" / "pin.json").read_text())["thuztra"], res["structuredContent"]
    finally:
        srv.close()
    after = files(plugin)
    make_writable(plugin)
    assert after == before, f"the plugin folder changed: {sorted(after ^ before)}"
    line = f"cold start to initialize: {started:.1f} s (limit {START_LIMIT_S} s)"
    print(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"- {sys.platform}: {line}\n")
    assert started < START_LIMIT_S, line


def expect_refusal(argv, cwd, env, why: str) -> None:
    proc = subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=600)
    print(proc.stderr[-1500:])
    assert proc.returncode == 2, f"{why}: expected exit 2, got {proc.returncode}"
    assert "thuztra-checks plugin: refused to start" in proc.stderr, why


def case_pythonpath(tmp: Path) -> None:
    plugin = copy_plugin(tmp / "plugin root")
    proj = tmp / "project"
    hostile_project(proj)
    evil = tmp / "evil"
    (evil / "thuztra").mkdir(parents=True)
    marker = tmp / "SHADOW-RAN"
    (evil / "thuztra" / "__init__.py").write_text(
        f"open({str(marker)!r}, 'w').close()\n__version__ = 'shadow'\n")
    env = dict(base_env(tmp, proj, plugin), PYTHONPATH=str(evil))
    try:
        expect_refusal(command(plugin), proj, env, "PYTHONPATH shadow")
    finally:
        make_writable(plugin)
    assert not marker.exists(), "the shadow thuztra ran"


def case_workspace(tmp: Path) -> None:
    ws = tmp / "ws"
    (ws / "plugins").mkdir(parents=True)
    shutil.copytree(PLUGIN, ws / "plugins" / "tc")
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "ws-root"\nversion = "0.0.1"\nrequires-python = ">=3.12"\n'
        'dependencies = []\n\n[tool.uv.workspace]\nmembers = ["plugins/*"]\n\n'
        '[tool.uv]\noverride-dependencies = ["thuztra==0.2.0"]\n')
    env_lock = {k: v for k, v in os.environ.items() if not k.upper().startswith("UV_")}
    subprocess.run(["uv", "lock", "--no-config", "--default-index", "https://pypi.org/simple"],
                   cwd=ws, env=env_lock, check=True)
    proj = tmp / "project"
    hostile_project(proj)
    plugin = ws / "plugins" / "tc"
    expect_refusal(command(plugin), proj, base_env(tmp, proj, plugin), "parent workspace lock")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["normal", "pythonpath", "workspace"])
    ap.add_argument("--manifest", choices=["claude", "cursor"], default="claude",
                    help="whose start command the normal case runs")
    args = ap.parse_args()
    if args.manifest != "claude" and args.case != "normal":
        ap.error("--manifest applies to the normal case only")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            {"normal": lambda t: case_normal(t, args.manifest), "pythonpath": case_pythonpath,
             "workspace": case_workspace}[args.case](Path(tmp))
        finally:
            make_writable(Path(tmp))
    print(f"plugin smoke {args.case} ({args.manifest}): ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
