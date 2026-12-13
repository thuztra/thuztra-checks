# SPDX-License-Identifier: Apache-2.0
"""make_splits and check_parameter_stability over MCP.

Threat model: an agent, or text injected into it, picks every argument.
Both tools take inline numbers only (no paths). The assets are CPU, memory
and the size of the reply, and the honesty of the result (a heuristic is
never shown as a published test, and nothing is combined into one result).
"""
import json
import time
import tracemalloc

import numpy as np
import pytest
from conftest import banned_hits
from mcp_util import (CANARY, CHECK_KEYS, CLAIM_RE, MCP_LINK, call, mcp_server, session,
                      strict_loads, text_of, wire)

import thuztra

WF = {"method": "walk_forward", "n": 1000, "train_size": 500, "test_size": 100, "embargo": 5}
KF = {"method": "purged_kfold", "n": 1000, "n_splits": 5, "embargo": 10}
STABILITY_KEYS = ["thuztra_version", "note", "grid_points", "parameters", "tolerance",
                  "best_metric", "neighbours", "checks", "link"]


def _plateau():
    return [{"params": [a, b], "metric": 1.0 - 0.01 * (abs(a - 3) + abs(b - 3))}
            for a in range(6) for b in range(6)]


def _spike():
    grid = [{"params": [a, b], "metric": 0.1} for a in range(6) for b in range(6)]
    grid[3 * 6 + 3]["metric"] = 1.0
    return grid


def _expand(ranges):
    return [i for r in ranges for i in range(r["start"], r["end"] + 1)]


def _tools():
    async def go(c):
        return await c.list_tools()
    return {t.name: t for t in session(go).tools}


# Happy paths ----------------------------------------------------------------
@pytest.mark.parametrize("args, lib", [
    (WF, lambda: thuztra.walk_forward_splits(1000, 500, 100, embargo=5)),
    ({**WF, "expanding": True, "step": 50},
     lambda: thuztra.walk_forward_splits(1000, 500, 100, embargo=5, expanding=True, step=50)),
    (KF, lambda: thuztra.purged_kfold_splits(1000, 5, embargo=10)),
    ({"method": "purged_kfold", "n": 7}, lambda: thuztra.purged_kfold_splits(7)),
])
def test_make_splits_ranges_match_the_library(args, lib):
    res = call("make_splits", args)
    assert res.is_error is False, text_of(res)
    data = res.structured_content
    want = list(lib())
    assert data["fold_count"] == len(data["folds"]) == len(want)
    for got, (train, test) in zip(data["folds"], want):
        assert _expand(got["train"]) == train.tolist()
        assert _expand(got["test"]) == test.tolist()
        assert got["train_count"] == train.size and got["test_count"] == test.size
        for r in got["train"] + got["test"]:
            assert r["count"] == r["end"] - r["start"] + 1
    assert data["max_folds"] == mcp_server.MAX_FOLDS
    assert data["source"] == mcp_server.SPLITS_SOURCE and "López de Prado" in data["source"]
    assert data["link"] == MCP_LINK
    assert text_of(res).rstrip("\n").splitlines()[-1] == MCP_LINK
    strict_loads(wire(res))


def test_make_splits_defaults():
    data = call("make_splits", {"method": "walk_forward", "n": 300, "train_size": 100,
                                "test_size": 50}).structured_content
    assert (data["step"], data["expanding"], data["embargo"], data["n_splits"]) == (50, False, 0, None)
    data = call("make_splits", {"method": "purged_kfold", "n": 300}).structured_content
    assert (data["n_splits"], data["embargo"], data["train_size"]) == (5, 0, None)
    # A purged k-fold middle fold has two training ranges, one each side.
    assert len(data["folds"][2]["train"]) == 2


def test_stability_plateau_passes_and_spike_fails():
    res = call("check_parameter_stability", {"grid": _plateau()})
    assert res.is_error is False, text_of(res)
    data = res.structured_content
    assert list(data) == STABILITY_KEYS
    (check,) = data["checks"]
    assert list(check) == CHECK_KEYS
    assert check["status"] == "pass" and check["value"] == 1.0 and check["cutoff"] == 0.5
    assert "no published test" in check["source"].lower()
    assert data["best_metric"] == 1.0 and data["neighbours"] == 8 and data["tolerance"] == 0.1
    assert (data["grid_points"], data["parameters"]) == (36, 2)
    assert "heuristic" in data["note"].lower()
    assert text_of(res).rstrip("\n").splitlines()[-1] == MCP_LINK

    res = call("check_parameter_stability", {"grid": _spike(), "tolerance": 0.2})
    assert res.is_error is False
    (check,) = res.structured_content["checks"]
    assert check["status"] == "fail" and check["value"] == 0.0
    assert res.structured_content["tolerance"] == 0.2


def test_stability_matches_the_library():
    rng = np.random.default_rng(5)
    grid = [{"params": [a, b, c], "metric": float(rng.normal(1, 0.2))}
            for a in (1, 2, 4) for b in (10, 20) for c in (0.1, 0.2, 0.3)]
    lib = thuztra.parameter_stability(
        {tuple(float(x) for x in p["params"]): p["metric"] for p in grid}, tolerance=0.15)
    (check,) = call("check_parameter_stability",
                    {"grid": grid, "tolerance": 0.15}).structured_content["checks"]
    assert check["value"] == lib.value and (check["status"] == "pass") == lib.passed


def test_stability_not_run_is_not_an_error():
    # No neighbours, and a best metric of zero or below: not run, never isError.
    for grid in ([{"params": [1], "metric": 0.5}],
                 [{"params": [a], "metric": -0.3 + 0.01 * a} for a in range(5)]):
        res = call("check_parameter_stability", {"grid": grid})
        assert res.is_error is False, text_of(res)
        (check,) = res.structured_content["checks"]
        assert check["status"] == "not run" and check["value"] is None and check["reason"]
        strict_loads(wire(res))


# Bad input: refused, with the fix -------------------------------------------
@pytest.mark.parametrize("args, fixed", [
    ({"method": "walkforward", "n": 100}, mcp_server.METHOD_ERROR),
    ({"method": None, "n": 100}, mcp_server.METHOD_ERROR),
    ({"n": 100}, mcp_server.METHOD_ERROR),
    ({"method": "purged_kfold"}, mcp_server.SPLIT_N_ERROR),
    ({"method": "purged_kfold", "n": "100"}, mcp_server.SPLIT_N_ERROR),
    ({"method": "purged_kfold", "n": 100.0}, mcp_server.SPLIT_N_ERROR),
    ({"method": "purged_kfold", "n": True}, mcp_server.SPLIT_N_ERROR),
    ({"method": "purged_kfold", "n": 1}, mcp_server.SPLIT_N_ERROR),
    ({"method": "purged_kfold", "n": 100, "embargo": -1}, mcp_server.SPLIT_SIZE_ERROR),
    ({"method": "walk_forward", "n": 100}, mcp_server.WF_NEEDS_ERROR),
    ({"method": "walk_forward", "n": 100, "train_size": 50}, mcp_server.WF_NEEDS_ERROR),
    ({"method": "walk_forward", "n": 100, "train_size": 0, "test_size": 5},
     mcp_server.SPLIT_SIZE_ERROR),
    ({"method": "walk_forward", "n": 100, "train_size": 50, "test_size": 5, "step": 0},
     mcp_server.SPLIT_SIZE_ERROR),
    ({"method": "walk_forward", "n": 100, "train_size": 50, "test_size": 5, "expanding": 1},
     mcp_server.EXPANDING_ERROR),
    ({"method": "walk_forward", "n": 100, "train_size": 90, "test_size": 5, "embargo": 6},
     mcp_server.WF_TOO_LONG_ERROR),
    ({"method": "walk_forward", "n": 100, "train_size": 50, "test_size": 5, "n_splits": 3},
     mcp_server.KF_ONLY_ERROR),
    ({"method": "purged_kfold", "n": 100, "train_size": 50}, mcp_server.WF_ONLY_ERROR),
    ({"method": "purged_kfold", "n": 100, "expanding": False}, mcp_server.WF_ONLY_ERROR),
    ({"method": "purged_kfold", "n": 100, "n_splits": 1}, mcp_server.N_SPLITS_ERROR),
    ({"method": "purged_kfold", "n": 10, "n_splits": 11}, mcp_server.N_SPLITS_ERROR),
])
def test_make_splits_bad_input_refused(args, fixed):
    res = call("make_splits", args)
    assert res.is_error is True and text_of(res) == fixed
    assert res.structured_content is None


def test_make_splits_errors_name_a_fix():
    for text in (mcp_server.WF_NEEDS_ERROR, mcp_server.WF_ONLY_ERROR, mcp_server.KF_ONLY_ERROR,
                 mcp_server.WF_TOO_LONG_ERROR, mcp_server.N_SPLITS_ERROR,
                 mcp_server.FOLDS_ERROR, mcp_server.GRID_DUPLICATE_ERROR,
                 mcp_server.GRID_CELLS_ERROR):
        assert "Fix:" in text, text


@pytest.mark.parametrize("grid", [
    None, "grid", {}, [], [1.0, 2.0], [[1, 2], [2, 3]],
    [{"params": [1]}],
    [{"metric": 1.0}],
    [{"params": [1], "metric": 1.0, "extra": 1}],
    [{"params": 1, "metric": 1.0}],
    [{"params": [], "metric": 1.0}],
    [{"params": [1, 2, 3, 4, 5], "metric": 1.0}],
    [{"params": [1], "metric": 1.0}, {"params": [1, 2], "metric": 1.0}],
])
def test_stability_bad_grid_shape_refused(grid):
    res = call("check_parameter_stability", {"grid": grid})
    assert res.is_error is True and text_of(res) == mcp_server.GRID_ERROR


@pytest.mark.parametrize("point", [
    {"params": ["1"], "metric": 1.0}, {"params": [True], "metric": 1.0},
    {"params": [None], "metric": 1.0}, {"params": [[1]], "metric": 1.0},
    {"params": [1], "metric": "1.0"}, {"params": [1], "metric": None},
    {"params": [1], "metric": False}, {"params": [10**400], "metric": 1.0},
    {"params": [1], "metric": 1e301}, {"params": [1], "metric": -1e301},
])
def test_stability_bad_numbers_refused(point):
    grid = [point, {"params": [2], "metric": 0.5}]
    res = call("check_parameter_stability", {"grid": grid})
    assert res.is_error is True and text_of(res) == mcp_server.GRID_NUMBER_ERROR


def test_stability_nan_and_inf_strings_refused():
    # The SDK turns a JSON-looking string into a list before the tool runs.
    for raw in ('[{"params": [1], "metric": NaN}, {"params": [2], "metric": 1}]',
                '[{"params": [1], "metric": 1e999}, {"params": [2], "metric": 1}]'):
        res = call("check_parameter_stability", {"grid": raw})
        assert res.is_error is True, raw


def test_stability_duplicates_and_tolerance_refused():
    grid = [{"params": [1, 2], "metric": 1.0}, {"params": [1.0, 2], "metric": 0.9}]
    res = call("check_parameter_stability", {"grid": grid})
    assert res.is_error is True and text_of(res) == mcp_server.GRID_DUPLICATE_ERROR
    for tol in (0, 1, -0.1, 1.5, True, "0.1", [0.1]):
        args = {"grid": _plateau(), "tolerance": tol}
        res = call("check_parameter_stability", args)
        assert res.is_error is True and text_of(res) == mcp_server.TOLERANCE_ERROR, repr(tol)
    # NaN cannot cross the wire (the client sends null, the default), so call directly.
    text, data = mcp_server._check_parameter_stability(_plateau(), float("nan"))
    assert data is None and text == mcp_server.TOLERANCE_ERROR


# Limits ----------------------------------------------------------------------
def test_make_splits_huge_n_and_too_many_folds():
    for n in (mcp_server.MAX_SPLIT_N + 1, 10**9, 10**400):
        res = call("make_splits", {"method": "purged_kfold", "n": n})
        assert res.is_error is True and text_of(res) == mcp_server.SPLIT_N_ERROR
    # The fold count is refused before any split is made.
    t0 = time.monotonic()
    res = call("make_splits", {"method": "walk_forward", "n": 100_000, "train_size": 10,
                               "test_size": 1})
    assert time.monotonic() - t0 < 5
    assert res.is_error is True
    assert text_of(res) == mcp_server.FOLDS_ERROR.format(folds=99_990)
    res = call("make_splits", {"method": "purged_kfold", "n": 1000,
                               "n_splits": mcp_server.MAX_FOLDS + 1})
    assert res.is_error is True and text_of(res) == mcp_server.N_SPLITS_ERROR


@pytest.mark.parametrize("args", [
    {"method": "walk_forward", "n": 100_000, "train_size": 90_000, "test_size": 100},
    {"method": "walk_forward", "n": 100_000, "train_size": 100, "test_size": 999,
     "expanding": True},
    {"method": "purged_kfold", "n": 100_000, "n_splits": 100, "embargo": 50},
])
def test_make_splits_at_the_caps_stays_small(args):
    tracemalloc.start()
    t0 = time.monotonic()
    res = call("make_splits", args)
    elapsed = time.monotonic() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert res.is_error is False, text_of(res)
    assert res.structured_content["fold_count"] == 100
    assert len(wire(res).encode()) < 40_000, len(wire(res).encode())
    assert elapsed < 10 and peak < 100e6, (elapsed, peak)


def test_stability_limits():
    too_many = [{"params": [i], "metric": 1.0} for i in range(mcp_server.MAX_GRID_POINTS + 1)]
    res = call("check_parameter_stability", {"grid": too_many})
    assert res.is_error is True and text_of(res) == mcp_server.GRID_ERROR
    # 2,000 points whose distinct values make a 2000**2 = 4,000,000-cell dense grid.
    sparse = [{"params": [i, i], "metric": 1.0} for i in range(2000)]
    tracemalloc.start()
    res = call("check_parameter_stability", {"grid": sparse})
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert res.is_error is True and text_of(res) == mcp_server.GRID_CELLS_ERROR
    assert peak < 30e6, peak
    # At the caps: 10,000 points on a 100 x 100 grid, and a 4-parameter grid.
    full = [{"params": [a, b], "metric": 1.0 + 0.001 * a} for a in range(100) for b in range(100)]
    four = [{"params": [a, b, c, d], "metric": 1.0} for a in range(10) for b in range(10)
            for c in range(10) for d in range(10)]
    for grid in (full, four):
        t0 = time.monotonic()
        res = call("check_parameter_stability", {"grid": grid})
        assert res.is_error is False and time.monotonic() - t0 < 10
        assert len(wire(res).encode()) < 4096


# Shared rules ----------------------------------------------------------------
def test_canary_never_echoed():
    calls = [
        ("make_splits", {"method": CANARY, "n": 100}),
        ("make_splits", {"method": "purged_kfold", "n": CANARY}),
        ("make_splits", {"method": "walk_forward", "n": 100, "train_size": [CANARY],
                         "test_size": 5}),
        ("make_splits", {**KF, CANARY: CANARY}),
        ("check_parameter_stability", {"grid": CANARY}),
        ("check_parameter_stability", {"grid": [{"params": [CANARY], "metric": 1}]}),
        ("check_parameter_stability", {"grid": [{CANARY: [1], "metric": 1}]}),
        ("check_parameter_stability", {"grid": _plateau(), "tolerance": CANARY}),
        ("check_parameter_stability", {"grid": _plateau(), CANARY: CANARY}),
    ]
    errors = 0
    for name, args in calls:
        res = call(name, args)
        assert CANARY not in wire(res), (name, args)
        errors += bool(res.is_error)
    assert errors >= 7


def test_results_follow_the_output_schema():
    jsonschema = pytest.importorskip("jsonschema")
    tools = _tools()
    for name, args in (("make_splits", WF), ("make_splits", KF),
                       ("check_parameter_stability", {"grid": _plateau()}),
                       ("check_parameter_stability", {"grid": [{"params": [1], "metric": 1}]})):
        schema = tools[name].output_schema
        jsonschema.Draft202012Validator.check_schema(schema)
        res = call(name, args)
        jsonschema.validate(res.structured_content, schema)
        json.dumps(res.structured_content, allow_nan=False)


def test_descriptions_cross_reference_every_other_tool():
    tools = _tools()
    assert len(tools) == 4
    for name, tool in tools.items():
        for other in tools:
            if other != name:
                assert other in tool.description, (name, other)
    d = tools["make_splits"].description
    for word in ("method", "walk_forward", "purged_kfold", "embargo", "100000", "100 folds",
                 "isError", "no check"):
        assert word in d, word
    d = tools["check_parameter_stability"].description
    for word in ("grid", "params", "metric", "tolerance", "heuristic", "not a published test",
                 "not run", "isError", "No overall result"):
        assert word in d, word


def test_no_grade_or_claim_words():
    tools = _tools()
    blobs = [wire(call("make_splits", WF)), wire(call("make_splits", KF)),
             wire(call("check_parameter_stability", {"grid": _plateau()})),
             wire(call("check_parameter_stability", {"grid": _spike()}))]
    for name in ("make_splits", "check_parameter_stability"):
        t = tools[name]
        blobs += [t.description, json.dumps(t.input_schema), json.dumps(t.output_schema)]
    for blob in blobs:
        assert banned_hits(blob) == [] and CLAIM_RE.findall(blob) == [], blob[:120]
        low = blob.lower()
        for word in ("n_passed", "passed_count", "summary", "overall_status", "score"):
            assert word not in low, word


def test_busy_gives_fixed_error(monkeypatch):
    monkeypatch.setattr(mcp_server, "LOCK_WAIT_SECONDS", 0.2)
    assert mcp_server._LOCK.acquire(timeout=5)
    try:
        for name, args in (("make_splits", KF),
                           ("check_parameter_stability", {"grid": _plateau()})):
            res = call(name, args)
            assert res.is_error is True and text_of(res) == mcp_server.BUSY_ERROR
    finally:
        mcp_server._LOCK.release()
