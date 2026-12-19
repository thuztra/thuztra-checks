# SPDX-License-Identifier: Apache-2.0
"""MCP server tests: one test per attack class in the round-1 done list.

Threat model: an agent, or text injected into it, calls the tools with
hostile arguments. Assets: files outside the project, memory and CPU, the
JSON-RPC stream, and the honesty of the report.
"""
import json
import os
import sys
import threading
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import banned_hits
from mcp_util import (CANARY, CHECK_KEYS, CLAIM_RE, MCP_LINK, REPORT_KEYS, call, mcp_server,
                      root_uri, session, strict_loads, text_of, wire, write_matrix,
                      write_returns)

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(7)
GOOD = RNG.normal(0.001, 0.01, 300)


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    write_returns(p / "returns.csv", GOOD)
    write_matrix(p / "trials.csv", RNG.normal(0, 0.01, (300, 6)))
    return p


def _check(path, roots, tries=30, **extra):
    args = {"returns_csv_path": str(path), "tries": tries, **extra}
    return call("check_returns", args, roots=roots)


def _fixed_file_error():
    return mcp_server.FILE_ERROR


# 1 ------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX special files")
def test_mcp_special_files_rejected_fast(proj):
    fifo = proj / "pipe.csv"
    os.mkfifo(fifo)
    (proj / "dir.csv").mkdir()
    (proj / "zero.csv").symlink_to("/dev/zero")
    roots = [root_uri(proj)]
    for target in (fifo, proj / "dir.csv", proj / "zero.csv", "/dev/zero", "/dev/stdin",
                   "/proc/self/fd/0", "/proc/self/status"):
        t0 = time.monotonic()
        res = _check(target, roots)
        assert time.monotonic() - t0 < 1.0, target
        assert res.is_error is True, target
        assert text_of(res) == _fixed_file_error(), target
    # The inner loader on its own refuses non-regular files, without blocking.
    for target in (str(fifo), "/dev/zero", str(proj / "dir.csv")):
        if target == "/dev/zero" and not os.path.exists(target):
            continue
        t0 = time.monotonic()
        with pytest.raises(mcp_server.Unusable):
            mcp_server._read_regular_file(target)
        assert time.monotonic() - t0 < 1.0


# 2 ------------------------------------------------------------------------
def test_mcp_outside_root_uniform_error(proj, tmp_path):
    outside = tmp_path / "outside.csv"
    write_returns(outside, GOOD)  # readable, numeric, outside the root
    roots = [root_uri(proj)]
    targets = ["/etc/passwd", "/etc/shadow", str(proj / "missing.csv"),
               str(Path.home() / ".ssh" / "x.csv"), str(outside), "/etc/hostname.csv"]
    wires = {wire(_check(t, roots)) for t in targets}
    assert len(wires) == 1, wires
    res = _check(outside, roots)
    assert res.is_error is True and text_of(res) == _fixed_file_error()
    for t in targets:
        assert t not in text_of(res)
    # The same file is usable from inside the root.
    ok = _check(proj / "returns.csv", roots)
    assert ok.is_error is False


def test_mcp_roots_and_launch_dir(proj, tmp_path):
    # No roots capability: the launch directory is the project folder.
    args = {"returns_csv_path": str(proj / "returns.csv"), "tries": 30}
    assert call("check_returns", args, launch_dir=proj).is_error is False
    assert call("check_returns", args, launch_dir=tmp_path / "other").is_error is True
    # Roots given: they win over the launch directory.
    assert call("check_returns", args, launch_dir=tmp_path / "other",
                roots=[root_uri(proj)]).is_error is False
    assert call("check_returns", args, launch_dir=proj,
                roots=[root_uri(tmp_path / "other")]).is_error is True
    # A root with a space in it arrives percent-encoded.
    spaced = tmp_path / "my proj"
    spaced.mkdir()
    write_returns(spaced / "r.csv", GOOD)
    res = call("check_returns", {"returns_csv_path": str(spaced / "r.csv"), "tries": 3},
               roots=[root_uri(spaced)])
    assert res.is_error is False
    # Empty roots list: falls back to the launch directory.
    assert call("check_returns", args, launch_dir=proj, roots=[]).is_error is False
    # Non-file roots are ignored.
    assert call("check_returns", args, launch_dir=tmp_path / "other",
                roots=["https://example.com/x"]).is_error is True
    # Default (modern) client mode has no back-channel for roots/list: the
    # server falls back to the launch directory instead of failing.
    assert call("check_returns", args, launch_dir=proj, roots=[root_uri(proj)],
                mode="auto").is_error is False
    res = call("check_returns", args, launch_dir=tmp_path / "other", roots=[root_uri(proj)],
               mode="auto")
    assert res.is_error is True and text_of(res) == _fixed_file_error()
    # The filesystem root or the home folder is never used as a launch-dir fallback.
    assert mcp_server._fallback_root("/") is None
    assert mcp_server._fallback_root(str(Path.home())) is None
    # Nor any folder that contains the home folder (e.g. /home, /Users).
    assert mcp_server._fallback_root(str(Path.home().parent)) is None
    assert mcp_server._fallback_root(str(proj)) == os.path.realpath(proj)


# 3 ------------------------------------------------------------------------
UNC_AND_DEVICE = [r"\\h\s\x.csv", "//h/s/x.csv", r"\\?\C:\x.csv", r"\\.\pipe\x.csv",
                  "CON.csv", "/proj/a\\b.csv", "\\/h/s/x.csv"]


def test_mcp_windows_unc_device_rejected_before_fs(proj, monkeypatch):
    touched = []

    def boom(*a, **k):
        touched.append(a[:1])
        raise OSError("filesystem touched")
    outcomes = []
    for name in ("open", "stat", "lstat", "listdir", "scandir"):
        monkeypatch.setattr(os, name, boom)
    monkeypatch.setattr(os.path, "realpath", boom)
    monkeypatch.setattr(os.path, "exists", boom)
    try:
        for raw in UNC_AND_DEVICE:
            try:
                mcp_server._resolve_path(raw, [str(proj)])
                outcomes.append((raw, "accepted"))
            except mcp_server.Unusable:
                outcomes.append((raw, "rejected"))
            except BaseException as exc:  # noqa: BLE001  (recorded, asserted below)
                outcomes.append((raw, type(exc).__name__))
    finally:
        monkeypatch.undo()
    assert touched == [] and all(o == "rejected" for _, o in outcomes), (touched, outcomes)
    for raw in (r"\\h\s\x.csv", r"\\?\C:\x.csv", r"\\.\pipe\x.csv", r"C:\p\CON.csv",
                r"C:\p\nul.txt.csv", r"C:\p\x.csv:ads", "C:x.csv", r"\p\x.csv",
                r"C:\p\LPT9.csv", r"C:\p\conin$.csv", "//h/s/x.csv"):
        with pytest.raises(mcp_server.Unusable):
            mcp_server._classify_path(raw, windows=True)
    assert mcp_server._classify_path(r"C:\p\x.csv", windows=True) == r"C:\p\x.csv"
    for raw in UNC_AND_DEVICE:
        res = _check(raw, [root_uri(proj)])
        assert res.is_error is True and text_of(res) == _fixed_file_error()


# 4 ------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_mcp_symlink_escape_and_relative_rejected(proj, tmp_path, monkeypatch):
    secret = tmp_path / "secret.csv"
    write_returns(secret, GOOD)
    (proj / "link.csv").symlink_to(secret)
    (proj / "sub").mkdir()
    (proj / "sub" / "up.csv").symlink_to("../../secret.csv")
    (proj / "inside.csv").symlink_to(proj / "returns.csv")
    roots = [root_uri(proj)]
    monkeypatch.chdir(proj)
    for raw in (proj / "link.csv", proj / "sub" / "up.csv", "returns.csv", "./returns.csv",
                f"{proj}/../secret.csv", f"{proj}/sub/../../secret.csv", "~/x.csv"):
        res = _check(raw, roots)
        assert res.is_error is True and text_of(res) == _fixed_file_error(), raw
    # A symlink that stays inside the root is fine.
    assert _check(proj / "inside.csv", roots).is_error is False
    assert _check(f"{proj}/sub/../returns.csv", roots).is_error is False


# 5 ------------------------------------------------------------------------
def test_mcp_canary_never_echoed(proj):
    roots = [root_uri(proj)]
    named = proj / f"{CANARY}.csv"
    write_returns(named, GOOD, header=CANARY)
    bad_cells = proj / "bad.csv"
    bad_cells.write_text("ret\n" + "\n".join(f"{v:.6f}" for v in GOOD[:40]) + f"\n{CANARY}\n")
    wide = proj / "wide.csv"
    wide.write_text(f"{CANARY},b\n" + "\n".join(f"{v:.6f},{CANARY}" for v in GOOD[:40]) + "\n")
    binary = proj / "bin.csv"
    binary.write_bytes(b"\xff\xfe" + CANARY.encode() + b"\x00\x81")
    calls = [
        ("check_returns", {"returns_csv_path": str(named), "tries": 30}),
        ("check_returns", {"returns_csv_path": str(bad_cells), "tries": 30}),
        ("check_returns", {"returns_csv_path": str(wide), "tries": 30}),
        ("check_returns", {"returns_csv_path": str(binary), "tries": 30}),
        ("check_returns", {"returns_csv_path": f"/{CANARY}/x.csv", "tries": 30}),
        ("check_returns", {"returns_csv_path": str(named), "tries": CANARY}),
        ("check_returns", {"returns_csv_path": [CANARY], "tries": 30}),
        ("check_returns", {"returns": [CANARY] * 40, "tries": 30}),
        ("check_returns", {"returns": CANARY, "tries": 30}),
        ("check_returns", {"returns": {"a": CANARY}, "tries": 30}),
        ("check_returns", {"returns": list(GOOD), "tries": 30,
                           "trials_matrix_csv_path": str(wide)}),
        ("check_returns", {"returns": list(GOOD), "tries": 30, CANARY: CANARY}),
        ("list_checks", {CANARY: CANARY}),
    ]
    seen_error = 0
    for name, args in calls:
        res = call(name, args, roots=roots)
        assert CANARY not in wire(res), (name, args)
        seen_error += bool(res.is_error)
    assert seen_error >= 8


# 6 ------------------------------------------------------------------------
def test_mcp_file_caps(proj):
    roots = [root_uri(proj)]
    big = proj / "big.csv"
    with open(big, "wb") as fh:
        fh.truncate(mcp_server.MAX_FILE_BYTES + 1)  # sparse, regular file
    res = _check(big, roots)
    assert res.is_error is True and text_of(res) == _fixed_file_error()

    rows = proj / "rows.csv"
    rows.write_text("0.001\n-0.001\n" * ((mcp_server.MAX_ROWS + 2) // 2))
    res = _check(rows, roots)
    assert res.is_error is True and "100000" in text_of(res)

    cols = proj / "cols.csv"
    m = RNG.normal(0, 0.01, (40, mcp_server.MAX_COLUMNS + 1))
    write_matrix(cols, m)
    res = call("check_returns", {"returns": list(GOOD), "tries": 300,
                                 "trials_matrix_csv_path": str(cols)}, roots=roots)
    assert res.is_error is True and "256" in text_of(res)

    cells = proj / "cells.csv"
    n_rows = mcp_server.MAX_CELLS // 200 + 1
    write_matrix(cells, RNG.normal(0, 0.01, (n_rows, 200)))
    res = call("check_returns", {"returns": list(GOOD), "tries": 300,
                                 "trials_matrix_csv_path": str(cells)}, roots=roots)
    assert res.is_error is True and "2000000" in text_of(res)

    huge = proj / "huge.csv"
    huge.write_text("ret\n" + "\n".join(["0.5", "-0.5"] * 20) + "\n150\n")
    res = _check(huge, roots)
    assert res.is_error is True and "100" in text_of(res)


@pytest.mark.parametrize("shape", [(mcp_server.MAX_ROWS, mcp_server.MAX_CELLS // mcp_server.MAX_ROWS),
                                   (mcp_server.MAX_CELLS // mcp_server.MAX_COLUMNS,
                                    mcp_server.MAX_COLUMNS)])
def test_mcp_worst_case_at_caps_budget(tmp_path, shape):
    proj = tmp_path / "p"
    proj.mkdir()
    rng = np.random.default_rng(11)
    write_matrix(proj / "m.csv", rng.normal(0.0001, 0.01, shape))
    returns = [float(v) for v in rng.normal(0.0005, 0.01, 100_000)]
    write_returns(proj / "r.csv", returns)
    tracemalloc.start()
    t0 = time.monotonic()
    res = call("check_returns", {"returns_csv_path": str(proj / "r.csv"), "tries": 10**9,
                                 "trials_matrix_csv_path": str(proj / "m.csv")},
               roots=[root_uri(proj)])
    elapsed = time.monotonic() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert res.is_error is False, text_of(res)
    assert elapsed < 30, elapsed
    assert peak < 600e6, peak


# 7 ------------------------------------------------------------------------
def test_mcp_inline_cap_and_strict_types():
    ok = call("check_returns", {"returns": [float(v) for v in GOOD], "tries": 3})
    assert ok.is_error is False
    ints = call("check_returns", {"returns": [0] + [float(v) for v in GOOD], "tries": 3})
    assert ints.is_error is False
    bad_inputs = [
        [0.001] * (mcp_server.MAX_INLINE + 1),
        [True] + list(GOOD),
        ["0.01"] + list(GOOD),
        [None] + list(GOOD),
        [[0.01]] + list(GOOD),
        [10**400] + list(GOOD),
        [150.0] + list(GOOD),
        [-101] + list(GOOD),
        [1e308] * 150 + [-1e308] * 150,
        "0.01",
        {"a": 1},
        [],
    ]
    for returns in bad_inputs:
        res = call("check_returns", {"returns": returns, "tries": 3})
        assert res.is_error is True, str(returns)[:60]
        assert len(text_of(res)) < 300
    # Exactly one of returns and returns_csv_path.
    assert call("check_returns", {"tries": 3}).is_error is True
    assert call("check_returns", {"returns": list(GOOD), "returns_csv_path": "/x.csv",
                                  "tries": 3}).is_error is True


def test_mcp_inline_json_string_list_still_strict():
    # The SDK turns a JSON-looking string into a list before the tool runs.
    res = call("check_returns", {"returns": "[NaN, 0.01]", "tries": 3})
    assert res.is_error is True
    res = call("check_returns", {"returns": "[1e999] ", "tries": 3})
    assert res.is_error is True


# 8 ------------------------------------------------------------------------
def test_mcp_tries_bounds_and_no_tuning_params():
    base = {"returns": [float(v) for v in GOOD]}
    for tries in (0, -1, True, False, 1.5, 30.0, "30", 10**400, 10**9 + 1, None, [30]):
        res = call("check_returns", {**base, "tries": tries})
        assert res.is_error is True, repr(tries)[:40]
    for tries in (1, 10**9):
        assert call("check_returns", {**base, "tries": tries}).is_error is False

    async def tools(c):
        return await c.list_tools()
    listed = session(tools).tools
    props = {t.name: set((t.input_schema or {}).get("properties", {})) for t in listed}
    assert props["check_returns"] == {"returns", "returns_csv_path", "tries",
                                      "trials_matrix_csv_path", "lean_result_json_path"}
    assert props["list_checks"] == set()
    assert props["check_parameter_stability"] == {"grid", "tolerance"}
    assert props["make_splits"] == {"method", "n", "train_size", "test_size", "step",
                                    "expanding", "n_splits", "embargo"}
    schema = next(t for t in listed if t.name == "check_returns").input_schema
    assert schema["properties"]["tries"]["type"] == "integer"
    assert schema["properties"]["tries"]["maximum"] == 10**9
    # Tuning parameters are ignored, so they cannot blow up the cost.
    t0 = time.monotonic()
    res = call("check_returns", {**base, "tries": 3, "n_boot": 10**9, "partitions": 64,
                                 "seed": -1, "sharpe_variance": -5})
    assert res.is_error is False and time.monotonic() - t0 < 20


# 9 ------------------------------------------------------------------------
def test_overflow_input_never_passes_mcp(proj):
    big = np.concatenate([np.full(150, 1e308), np.full(150, -1e308)])
    big[0] = 5e307
    res = call("check_returns", {"returns": [float(v) for v in big], "tries": 3})
    assert res.is_error is True
    f = proj / "big.csv"
    f.write_text("ret\n" + "\n".join(repr(float(v)) for v in big) + "\n")
    res = _check(f, [root_uri(proj)])
    assert res.is_error is True
    col = big
    m = np.column_stack([col, col[::-1] * 0.9, RNG.normal(0, 0.01, 300)])
    mf = proj / "bigm.csv"
    mf.write_text("\n".join(",".join(repr(float(v)) for v in r) for r in m) + "\n")
    res = call("check_returns", {"returns": [float(v) for v in GOOD], "tries": 3,
                                 "trials_matrix_csv_path": str(mf)}, roots=[root_uri(proj)])
    assert res.is_error is True


# 11 -----------------------------------------------------------------------
def test_mcp_output_size_bounded(proj):
    roots = [root_uri(proj)]
    for args in ({"returns_csv_path": str(proj / "returns.csv"), "tries": 6,
                  "trials_matrix_csv_path": str(proj / "trials.csv")},
                 {"returns": [float(v) for v in GOOD], "tries": 10**9},
                 {"returns": [0.001] * 40, "tries": 3}):
        res = call("check_returns", args, roots=roots)
        assert len(wire(res).encode()) < 8192, len(wire(res))
    res = call("list_checks", {})
    assert len(wire(res).encode()) < 8192


# 12 -----------------------------------------------------------------------
def test_mcp_no_grade_fields(proj):
    async def tools(c):
        return await c.list_tools(), c.instructions, c.server_info
    listed, instructions, info = session(tools)
    assert sorted(t.name for t in listed.tools) == ["check_parameter_stability", "check_returns", "list_checks", "make_splits"]

    # All checks fail or do not run: still not an error.
    losing = RNG.normal(-0.002, 0.01, 300)
    trials = proj / "noise.csv"
    write_matrix(trials, RNG.normal(-0.001, 0.01, (300, 8)))
    res = call("check_returns", {"returns": [float(v) for v in losing], "tries": 8,
                                 "trials_matrix_csv_path": str(trials)},
               roots=[root_uri(proj)])
    assert res.is_error is False
    data = res.structured_content
    assert list(data) == REPORT_KEYS
    assert all(list(c) == CHECK_KEYS for c in data["checks"])
    assert {c["status"] for c in data["checks"]} <= {"fail", "not run"}
    assert data["link"] == MCP_LINK
    assert len(data["checks"]) == 6

    blobs = [wire(listed), instructions or "", info.model_dump_json(by_alias=True), wire(res),
             wire(call("list_checks", {})),
             (ROOT / "server.json").read_text(encoding="utf-8")]
    for blob in blobs:
        assert banned_hits(blob) == [], banned_hits(blob)
        low = blob.lower()
        for word in ("n_passed", "passed_count", "summary", "overall_status", "score"):
            assert word not in low, word


# 13 -----------------------------------------------------------------------
def _mcp_section(readme: str) -> str:
    start = readme.index("## MCP server")
    end = readme.find("\n## ", start + 5)
    return readme[start:end if end != -1 else None]


def test_mcp_descriptions_no_claims():
    async def tools(c):
        return await c.list_tools(), c.instructions
    listed, instructions = session(tools)
    assert instructions and "self-reported" in instructions
    texts = [instructions]
    for t in listed.tools:
        texts.append(t.description or "")
        texts.append(json.dumps(t.input_schema))
        texts.append(json.dumps(t.output_schema))
        # Every tool that takes a trial count says it is self-reported.
        takes_tries = "tries" in (t.input_schema or {}).get("properties", {})
        assert "self-reported" in (t.description or "") or not takes_tries, t.name
    texts.append(wire(call("list_checks", {})))
    server_json = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    texts += [server_json.get("description", ""), server_json.get("title", "")]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = _mcp_section(readme)
    texts.append(section)
    for text in texts:
        assert CLAIM_RE.findall(text) == [], (CLAIM_RE.findall(text), text[:120])
    # Class 17: the README states the OpenTelemetry condition next to the no-telemetry claim.
    assert "sends nothing unless you configure OpenTelemetry yourself" in " ".join(section.split())


# 15 -----------------------------------------------------------------------
def test_mcp_calls_serialized(monkeypatch):
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}
    real = mcp_server.run_checks

    def tracked(*a, **k):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.1)
        try:
            return real(*a, **{**k, "n_boot": 200})
        finally:
            with lock:
                state["now"] -= 1

    monkeypatch.setattr(mcp_server, "run_checks", tracked)
    import anyio

    async def many(c):
        results = []

        async def one():
            results.append(await c.call_tool("check_returns",
                                             {"returns": [float(v) for v in GOOD], "tries": 3}))
        async with anyio.create_task_group() as tg:
            for _ in range(8):
                tg.start_soon(one)
        return results

    results = session(many)
    assert len(results) == 8 and not any(r.is_error for r in results)
    assert state["peak"] == 1, state


def test_mcp_busy_gives_fixed_error(monkeypatch):
    monkeypatch.setattr(mcp_server, "LOCK_WAIT_SECONDS", 0.2)
    assert mcp_server._LOCK.acquire(timeout=5)
    try:
        res = call("check_returns", {"returns": [float(v) for v in GOOD], "tries": 3})
    finally:
        mcp_server._LOCK.release()
    assert res.is_error is True and text_of(res) == mcp_server.BUSY_ERROR


# 18 -----------------------------------------------------------------------
def test_mcp_link_ref_mcp():
    res = call("check_returns", {"returns": [float(v) for v in GOOD], "tries": 3})
    assert text_of(res).rstrip("\n").splitlines()[-1] == MCP_LINK
    assert res.structured_content["link"] == MCP_LINK
    assert "self-reported" in text_of(res)
    assert call("list_checks", {}).structured_content["link"] == MCP_LINK


def test_mcp_not_run_value_is_null():
    res = call("check_returns", {"returns": [float(v) for v in GOOD], "tries": 3})
    checks = res.structured_content["checks"]
    not_run = [c for c in checks if c["status"] == "not run"]
    assert not_run and all(c["value"] is None and c["reason"] for c in not_run)
    strict_loads(wire(res))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        json.dumps(res.structured_content, allow_nan=False)


def test_mcp_row_cap_counts_every_line_ending(proj):
    # Self-attack finding: the byte precheck counted only "\n", while the CSV
    # reader also splits on a lone "\r", so a CR-only file was parsed in full.
    roots = [root_uri(proj)]
    cr = proj / "cr.csv"
    cr.write_bytes(b"0.001\r-0.002\r" * 200_000)  # 400,000 rows
    tracemalloc.start()
    res = _check(cr, roots)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert res.is_error is True and text_of(res) == mcp_server.ROWS_ERROR
    assert peak < 30e6, peak
    # A CR-only or CRLF matrix within the caps still works.
    m = RNG.normal(0, 0.01, (300, 4))
    for sep in (b"\r", b"\r\n"):
        f = proj / "m.csv"
        f.write_bytes(sep.join(",".join(f"{v:.6f}" for v in r).encode() for r in m) + sep)
        res = call("check_returns", {"returns": [float(v) for v in GOOD], "tries": 4,
                                     "trials_matrix_csv_path": str(f)}, roots=roots)
        assert res.is_error is False and res.structured_content["trial_matrix_columns"] == 4
