# SPDX-License-Identifier: Apache-2.0
"""LEAN / QuantConnect backtest result import (thuztra.lean).

Threat model: the input is the user's own local result file. Risks: a crash
on odd input, silently wrong returns (cumulative equity used as returns,
wrong sort order, duplicated timestamps, intraday and daily points mixed,
a resampled summary file), and path handling. One test (or more) per risk.
"""
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from thuztra import InputError
from thuztra.lean import (daily_equity, parse_lean_json, returns_from_lean,
                          returns_from_lean_result)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "lean-result-candle.json"

# The fixture's last equity of each UTC day, by hand: Mon 101000, Tue 99990,
# Wed 101000, Thu 100495, Fri 101500, (Sat and Sun flat, left out), Mon 102515.
EXPECTED = [99990 / 101000 - 1, 101000 / 99990 - 1, 100495 / 101000 - 1,
            101500 / 100495 - 1, 102515 / 101500 - 1]

DAY = 86_400
MON = 1_704_067_200  # 2024-01-01 00:00 UTC, a Monday


def _fixture():
    return json.loads(FIXTURE.read_text())


def _equity(result):
    return result["charts"]["Strategy Equity"]["series"]["Equity"]["values"]


def _with_values(values):
    r = _fixture()
    r["charts"]["Strategy Equity"]["series"]["Equity"]["values"] = values
    return r


def _write(tmp_path, obj, name="123.json"):
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return p


# -------------------------------------------------------------- formats ---

def test_candle_format_fixture_gives_daily_returns():
    got = returns_from_lean(FIXTURE)
    np.testing.assert_allclose(got, EXPECTED, rtol=0, atol=1e-15)


def test_returns_are_not_the_cumulative_equity():
    got = returns_from_lean(FIXTURE)
    assert np.all(np.abs(got) < 0.02)
    assert got.size == 5  # one per trading day after the first, not one per point


def test_pair_format_gives_same_returns():
    pairs = [[p[0], p[4]] for p in _equity(_fixture())]
    np.testing.assert_allclose(returns_from_lean_result(_with_values(pairs)), EXPECTED,
                               rtol=0, atol=1e-15)


def test_old_xy_object_format_and_pascal_case_keys():
    points = [{"x": p[0], "y": p[4]} for p in _equity(_fixture())]
    old = {"Charts": {"Strategy Equity": {"Name": "Strategy Equity", "Series": {
        "Equity": {"Name": "Equity", "SeriesType": 0, "Values": points}}}}}
    np.testing.assert_allclose(returns_from_lean_result(old), EXPECTED, rtol=0, atol=1e-15)


def test_other_charts_and_series_are_ignored():
    r = _fixture()
    r["charts"]["Strategy Equity"]["series"]["Return"]["values"] = [[MON, 99.0]]
    r["charts"]["Benchmark"]["series"]["Benchmark"]["values"] = [[MON, -5.0]]
    np.testing.assert_allclose(returns_from_lean_result(r), EXPECTED, rtol=0, atol=1e-15)


# ------------------------------------------------- order and duplicates ---

def test_shuffled_points_give_same_returns():
    values = _equity(_fixture())
    shuffled = [values[i] for i in np.random.default_rng(3).permutation(len(values))]
    np.testing.assert_allclose(returns_from_lean_result(_with_values(shuffled)), EXPECTED,
                               rtol=0, atol=1e-15)


def test_duplicate_timestamp_later_point_wins():
    values = _equity(_fixture())
    # A second point at Monday 20:00 (the day's last time), later in the file.
    dup = values + [[1_704_744_000, 0, 0, 0, 103530.0]]
    got = returns_from_lean_result(_with_values(dup))
    assert got[-1] == pytest.approx(103530 / 101500 - 1)
    # Earlier in the file: it loses to the original point.
    got = returns_from_lean_result(_with_values([[1_704_744_000, 0, 0, 0, 1.0]] + values))
    np.testing.assert_allclose(got, EXPECTED, rtol=0, atol=1e-15)


def test_daily_equity_takes_last_point_of_each_utc_day():
    days, eq = daily_equity([[MON + 5 * 3600, 1.0], [MON + 23 * 3600, 2.0],
                             [MON + DAY, 3.0], [MON + DAY + 1, 4.0]])
    assert days.tolist() == [MON // DAY, MON // DAY + 1]
    assert eq.tolist() == [2.0, 4.0]


def test_weekend_with_moves_is_kept():
    # A crypto-style weekend: Saturday's equity differs, so it is a return.
    values = [[MON + d * DAY + 3600, 100.0 + d * (1 if d % 2 else -0.5)] for d in range(8)]
    got = returns_from_lean_result(_with_values(values))
    assert got.size == 7


def test_resampled_summary_file_is_refused():
    weekly = [[MON + 7 * d * DAY, 100.0 + d] for d in range(40)]
    with pytest.raises(InputError, match="more than a day apart"):
        returns_from_lean_result(_with_values(weekly))


# ------------------------------------------------------------- bad input ---

@pytest.mark.parametrize("text, match", [
    ("{not json", "not valid JSON"),
    ("", "not valid JSON"),
    ("[1, 2]", "not a JSON object"),
    ('{"statistics": {}}', "no charts"),
    ('{"charts": {"Benchmark": {}}}', "no \"Strategy Equity\" chart"),
    ('{"charts": {"Strategy Equity": {"series": {"Return": {}}}}}', "no \"Equity\" series"),
    ('{"charts": {"Strategy Equity": {"series": {"Equity": {"values": []}}}}}', "no values"),
    ('{"charts": {"Strategy Equity": {"series": {"Equity": {"values": '
     '[[1704085200, NaN, NaN, NaN, NaN]]}}}}}', "NaN or Infinity"),
    ('{"charts": {"Strategy Equity": {"series": {"Equity": {"values": '
     '[[1704085200, 1, 1, 1, Infinity]]}}}}}', "NaN or Infinity"),
    ("[" * 100_000 + "]" * 100_000, "nested too deeply|not a JSON object"),
])
def test_malformed_files_raise_input_error(tmp_path, text, match):
    with pytest.raises(InputError, match=match) as exc:
        returns_from_lean(_write(tmp_path, text))
    assert exc.value.fix


def test_not_utf8_is_refused(tmp_path):
    p = tmp_path / "r.json"
    p.write_bytes(b"\xff\xfe{\x00")
    with pytest.raises(InputError, match="not UTF-8"):
        returns_from_lean(p)


@pytest.mark.parametrize("bad_point, match", [
    ([MON, 1, 1, 1, None], "missing, NaN or non-numeric"),
    ([MON, 1, 1, 1, "100"], "missing, NaN or non-numeric"),
    ([MON, 1, 1, 1, True], "missing, NaN or non-numeric"),
    ([MON, 1, 1, 1, 1e999], "missing, NaN or non-numeric"),   # json.dumps writes Infinity
    ({"x": MON}, "missing, NaN or non-numeric"),
    ([MON, 1, 1], "is not"),
    ("2024-01-01", "is not"),
    (None, "is not"),
    ([MON + 0.5, 100.0], "whole number of seconds"),
    ([MON * 1000, 100.0], "outside 1970 to 2100"),
    ([-1, 100.0], "outside 1970 to 2100"),
    (["1704067200", 100.0], "whole number of seconds"),
])
def test_bad_points_name_the_problem(bad_point, match):
    values = _equity(_fixture()) + [bad_point]
    with pytest.raises(InputError, match=match):
        returns_from_lean_result(_with_values(values))


def test_constant_equity_is_refused():
    flat = [[MON + d * DAY, 100000.0] for d in range(40)]
    with pytest.raises(InputError, match="never changes"):
        returns_from_lean_result(_with_values(flat))


def test_zero_or_negative_equity_is_refused():
    values = copy.deepcopy(_equity(_fixture()))
    values[5][4] = 0.0
    with pytest.raises(InputError, match="zero or negative"):
        returns_from_lean_result(_with_values(values))


def test_single_day_is_refused():
    with pytest.raises(InputError, match="fewer than 2 days"):
        returns_from_lean_result(_with_values([[MON, 1.0], [MON + 60, 2.0]]))


def test_nan_literal_inside_unrelated_section_is_refused():
    # Strict: a NaN anywhere means the file is not a valid LEAN result.
    with pytest.raises(InputError, match="NaN or Infinity"):
        parse_lean_json(b'{"statistics": {"x": NaN}, "charts": {}}')


def test_error_texts_never_echo_file_content(tmp_path):
    canary = "CANARYzq7x"
    r = _fixture()
    r["charts"] = {canary: {}}
    with pytest.raises(InputError) as exc:
        returns_from_lean(_write(tmp_path, r, name=f"{canary}.json"))
    assert canary not in str(exc.value) and canary not in (exc.value.fix or "")


# ----------------------------------------------------------------- paths ---

def test_path_with_spaces_and_unicode(tmp_path):
    d = tmp_path / "my backtests é"
    d.mkdir()
    p = d / "123.json"
    p.write_bytes(FIXTURE.read_bytes())
    np.testing.assert_allclose(returns_from_lean(str(p)), EXPECTED, rtol=0, atol=1e-15)


@pytest.mark.parametrize("where", ["missing", "folder"])
def test_unreadable_paths_raise_input_error(tmp_path, where):
    p = tmp_path / "nope.json"
    if where == "folder":
        p.mkdir()
    with pytest.raises(InputError, match="cannot read the LEAN result file") as exc:
        returns_from_lean(p)
    assert str(tmp_path) not in str(exc.value) + (exc.value.fix or "")


# ------------------------------------------------------------------- CLI ---

def _long_result(tmp_path, n_days=60):
    rng = np.random.default_rng(11)
    eq = 100000 * np.cumprod(1 + rng.normal(0.001, 0.01, n_days))
    values = [[MON + d * DAY + 20 * 3600, float(v), float(v), float(v), float(v)]
              for d, v in enumerate(eq)]
    return _write(tmp_path, _with_values(values))


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "thuztra", *map(str, args)],
                          capture_output=True, text=True, timeout=120)


def test_cli_from_lean_runs_checks(tmp_path):
    proc = _cli("check", "--from-lean", _long_result(tmp_path), "--tries", "5", "--json",
                "--n-boot", "200")
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["schema_version"] == 1 and "error" not in out
    assert out["observations"] == 59


def test_cli_needs_exactly_one_input(tmp_path):
    lean = _long_result(tmp_path)
    csv = tmp_path / "r.csv"
    csv.write_text("0.01\n-0.01\n0.02\n")
    for args in (("check", "--tries", "5"),
                 ("check", csv, "--from-lean", lean, "--tries", "5")):
        proc = _cli(*args)
        assert proc.returncode == 2, args
        assert "--from-lean" in proc.stderr and "fix:" in proc.stderr


def test_cli_bad_lean_file_exits_2(tmp_path):
    p = _write(tmp_path, '{"charts": {}}')
    proc = _cli("check", "--from-lean", p, "--tries", "5", "--json")
    assert proc.returncode == 2
    err = json.loads(proc.stdout)["error"]
    assert err["code"] == "bad_input" and "Strategy Equity" in err["message"]
    assert str(tmp_path) not in proc.stdout + proc.stderr


def test_cli_still_refuses_equity_curve_csv(tmp_path):
    # The LEAN import converts equity to returns; a CSV of equity stays refused.
    csv = tmp_path / "equity.csv"
    csv.write_text("\n".join(str(100000 * 1.001 ** i) for i in range(40)) + "\n")
    proc = _cli("check", csv, "--tries", "5")
    assert proc.returncode == 2 and "prices" in proc.stderr


# ------------------------------------------------------------------- MCP ---

mcp_util = pytest.importorskip("mcp_util")


def test_mcp_lean_path_inside_roots_only(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    inside = _long_result(proj)
    other = tmp_path / "other"
    other.mkdir()
    outside = _long_result(other)
    roots = [mcp_util.root_uri(proj)]
    ok = mcp_util.call("check_returns", {"lean_result_json_path": str(inside), "tries": 5},
                       roots=roots)
    assert ok.is_error is False, mcp_util.text_of(ok)
    assert ok.structured_content["checks"]
    bad = mcp_util.call("check_returns", {"lean_result_json_path": str(outside), "tries": 5},
                        roots=roots)
    assert bad.is_error is True
    assert mcp_util.text_of(bad) == mcp_util.mcp_server.FILE_ERROR
    # A symlink inside the root that points outside it.
    link = proj / "link.json"
    link.symlink_to(outside)
    res = mcp_util.call("check_returns", {"lean_result_json_path": str(link), "tries": 5},
                        roots=roots)
    assert res.is_error is True


def test_mcp_lean_path_suffix_and_one_of(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    lean = _long_result(proj)
    renamed = proj / "result.csv"
    renamed.write_bytes(lean.read_bytes())
    roots = [mcp_util.root_uri(proj)]
    # The .json path is the only suffix lean_result_json_path takes, and the
    # .csv parameter does not take a .json file.
    for args in ({"lean_result_json_path": str(renamed), "tries": 5},
                 {"returns_csv_path": str(lean), "tries": 5},
                 {"lean_result_json_path": "relative/123.json", "tries": 5},
                 {"lean_result_json_path": "//host/share/123.json", "tries": 5}):
        res = mcp_util.call("check_returns", args, roots=roots)
        assert res.is_error is True, args
    both = mcp_util.call("check_returns", {"lean_result_json_path": str(lean),
                                           "returns": [0.01] * 40, "tries": 5}, roots=roots)
    assert both.is_error is True
    assert mcp_util.text_of(both) == mcp_util.mcp_server.ONE_OF_ERROR


def test_mcp_bad_lean_file_gives_fixed_text(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    p = _write(proj, {"charts": {"CANARYzq7x": {}}})
    res = mcp_util.call("check_returns", {"lean_result_json_path": str(p), "tries": 5},
                        roots=[mcp_util.root_uri(proj)])
    assert res.is_error is True
    assert "Strategy Equity" in mcp_util.text_of(res)
    assert "CANARYzq7x" not in mcp_util.wire(res)
