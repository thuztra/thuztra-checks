# SPDX-License-Identifier: Apache-2.0
"""Tool-selection eval: do the MCP tool descriptions lead an agent to the right
tool and arguments?

    uv run --extra mcp python evals/tool_selection/run_eval.py [--model sonnet] [--only ID]

For each case in cases.json it makes a throwaway project folder with the CSV
files the request names, connects this repo's MCP server (and no other) to
`claude -p` with every built-in tool turned off, and reads which thuztra tool
the agent called and with what arguments. Nothing here reads credentials:
`claude` uses its own sign-in.

The decisive call of a run is its first call to the first tool of TOOLS that
it called (check_returns, then check_parameter_stability, then make_splits,
then list_checks), else none. `grade` compares it with the case's `expect`:

- tool: one of TOOLS, or null (no thuztra tool is right).
- args: exact values. Path arguments are given as file names; the call must
  use an absolute path that ends in that name.
- one_of: argument names that must be present (value not compared).
- returns_len: length the inline `returns` list must have.
Any argument not named in args or one_of fails the case.

Exit 0 when the eval ran (whatever the score), 2 when it could not run.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SERVER = "thuztra"
PREFIX = f"mcp__{SERVER}__"
PATH_ARGS = ("returns_csv_path", "trials_matrix_csv_path")
# Every served tool, in the order that picks the decisive call.
TOOLS = ("check_returns", "check_parameter_stability", "make_splits", "list_checks")


def grade(case: dict, call: tuple[str, dict] | None) -> bool:
    exp = case["expect"]
    if exp["tool"] is None or call is None:
        return exp["tool"] is None and call is None
    tool, args = call
    if tool != exp["tool"]:
        return False
    want = exp.get("args", {})
    allowed = set(want) | set(exp.get("one_of", []))
    if set(args) - allowed or not set(exp.get("one_of", [])) <= set(args):
        return False
    for k, v in want.items():
        got = args.get(k)
        if k in PATH_ARGS:
            if not isinstance(got, str) or not os.path.isabs(got) or Path(got).name != v:
                return False
        elif got != v or type(got) is not type(v):
            return False
    n = exp.get("returns_len")
    return n is None or (isinstance(args.get("returns"), list) and len(args["returns"]) == n)


def _write_files(proj: Path, files: list[dict]) -> None:
    import numpy as np
    rng = np.random.default_rng(1)
    for f in files:
        p = proj / f["name"]
        if f["kind"] == "returns":
            p.write_text("date,ret\n" + "".join(f"d{i},{v:.6f}\n" for i, v in
                                                 enumerate(rng.normal(0.001, 0.01, 300))))
        elif f["kind"] == "matrix":
            m = rng.normal(0.0, 0.01, (300, f["columns"]))
            p.write_text("".join(",".join(f"{v:.6f}" for v in row) + "\n" for row in m))
        elif f["kind"] == "prices":
            p.write_text("close\n" + "".join(f"{100 * 1.001 ** i:.4f}\n" for i in range(300)))


def _decisive(calls: list[tuple[str, dict]]) -> tuple[str, dict] | None:
    for want in TOOLS:
        for c in calls:
            if c[0] == want:
                return c
    return None


def run_case(case: dict, claude: str, model: str | None, timeout: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="thuztra-eval-") as tmp:
        proj = Path(tmp) / "project"
        proj.mkdir()
        _write_files(proj, case["files"])
        cfg = Path(tmp) / "mcp.json"
        cfg.write_text(json.dumps({"mcpServers": {SERVER: {
            "command": sys.executable, "args": ["-m", "thuztra", "mcp"]}}}))
        argv = [claude, "-p", case["request"], "--mcp-config", str(cfg), "--strict-mcp-config",
                "--tools", "", "--allowedTools", *(PREFIX + t for t in TOOLS),
                "--max-turns", "3", "--no-session-persistence",
                "--output-format", "stream-json", "--verbose"]
        if model:
            argv += ["--model", model]
        proc = subprocess.run(argv, cwd=proj, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    calls, other, final = [], [], ""
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "result":
            final = str(ev.get("result") or "")
        if ev.get("type") != "assistant":
            continue
        for block in ev.get("message", {}).get("content", []):
            if block.get("type") != "tool_use":
                continue
            name = block.get("name", "")
            if name.startswith(PREFIX):
                calls.append((name[len(PREFIX):], block.get("input") or {}))
            else:
                other.append(name)
    decisive = _decisive(calls)
    return {"id": case["id"], "pass": grade(case, decisive), "expect": case["expect"],
            "calls": [[n, {k: (f"<{len(v)} values>" if k == "returns" else v)
                           for k, v in a.items()}] for n, a in calls],
            "other_tools": other, "exit": proc.returncode, "answer": final[:300]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=None)
    ap.add_argument("--only", default=None, help="run one case id")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default=None, help="write the results as JSON here")
    args = ap.parse_args(argv)
    claude = shutil.which("claude")
    if claude is None:
        print("error: the claude command is not on PATH", file=sys.stderr)
        return 2
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]
    results = []
    for case in cases:
        r = run_case(case, claude, args.model, args.timeout)
        results.append(r)
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {r['id']}  calls={r['calls']}", flush=True)
    passed = sum(r["pass"] for r in results)
    print(f"\n{passed} of {len(results)} cases chose the expected tool and arguments")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
