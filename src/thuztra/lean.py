# SPDX-License-Identifier: Apache-2.0
"""Daily returns from a QuantConnect / LEAN backtest result JSON file.

The file is the full result LEAN writes for a backtest, ``<id>.json`` (local
``lean backtest`` puts it in the project's ``backtests/<timestamp>/`` folder).
This module only parses it as JSON text: it never imports, evaluates or runs
anything from the file, and makes no network calls.

Where the numbers come from (LEAN source, QuantConnect/Lean at aac96bd):

- ``Engine/Results/BaseResultsHandler.cs``: the chart "Strategy Equity" holds a
  candlestick series "Equity" (``StrategyEquityKey``, ``EquityKey``). Results
  are written with camelCase property names but dictionary keys unchanged
  (``ProcessDictionaryKeys = false``), so the path is
  ``charts -> "Strategy Equity" -> series -> "Equity" -> values``. Older files
  use PascalCase (``Charts``, ``Series``, ``Values``); LEAN's own reader
  (``Common/Util/SeriesJsonConverter.cs``) accepts both, and so does this one.
- ``Common/Util/CandlestickJsonConverter.cs``: a point is
  ``[time, open, high, low, close]``; older files hold ``{"x": time, "y": value}``
  objects or ``[time, value]`` pairs. Time is in Unix seconds (UTC).
- ``Engine/AlgorithmManager.cs`` and ``BacktestingResultHandler.cs``: equity is
  sampled at midnight every calendar day and also intraday (about 4000 samples
  per backtest), so the points are not evenly spaced.

The returns: the last equity value of each UTC calendar day, then
value[d] / value[d-1] - 1. A Saturday or Sunday whose value equals the day
before is a closed-market day and is left out (no return is lost: the next
return starts from the same value). The result file holds no count of the
variants tried, so ``--tries`` is still needed.
"""

from __future__ import annotations

import io
import json
import math

import numpy as np

from ._validate import InputError, as_returns

STRATEGY_EQUITY = "Strategy Equity"
EQUITY = "Equity"

# Result files carry every order too, so they can be much larger than a
# returns CSV. Read at most this many bytes.
MAX_LEAN_BYTES = 128 * 1024 * 1024

SECONDS_PER_DAY = 86_400
# 2100-01-01 in Unix seconds. Later times are most likely milliseconds.
MAX_UNIX_SECONDS = 4_102_444_800

LEAN_FIX = ("Give the full backtest result file <id>.json: from `lean backtest`, the "
            "<id>.json in the backtests/<timestamp>/ folder, not the other .json files "
            "there, whose equity is resampled or missing. It must hold "
            "charts -> \"Strategy Equity\" -> series -> \"Equity\".")
RUN_EXAMPLE = "thuztra-checks check --from-lean backtests/2026-01-01_00-00-00/123.json --tries 30"


def _bad(message: str, fix: str = LEAN_FIX) -> InputError:
    return InputError(message, fix=fix)


def _reject_constant(_name: str):
    raise _bad("the LEAN result file has a NaN or Infinity value",
               fix="Re-run the backtest; a valid result has only finite numbers.")


def read_lean_bytes(path) -> bytes:
    """Bytes of the file at ``path``, at most MAX_LEAN_BYTES."""
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_LEAN_BYTES + 1)
    except (OSError, ValueError, TypeError) as exc:
        raise _bad("cannot read the LEAN result file (missing, a folder, or no permission)",
                   fix=f"Check the path, then run: {RUN_EXAMPLE}") from exc
    if len(data) > MAX_LEAN_BYTES:
        raise _bad("the LEAN result file is larger than 128 MiB",
                   fix="Export the equity curve instead: per-day returns as a CSV "
                       "(one column, 0.01 = 1%), then run: thuztra-checks check returns.csv "
                       "--tries 30")
    return data


def parse_lean_json(data: bytes):
    """The parsed JSON value. Refuses non-UTF-8 text, bad JSON, NaN and Infinity."""
    try:
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig") as fh:
            text = fh.read()
    except UnicodeDecodeError as exc:
        raise _bad("the LEAN result file is not UTF-8 text") from exc
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise _bad("the LEAN result file is not valid JSON") from exc
    except RecursionError as exc:
        raise _bad("the LEAN result file is nested too deeply to read") from exc


def _key(obj: dict, *names: str):
    for n in names:
        if n in obj:
            return obj[n]
    return None


def _equity_values(result) -> list:
    if not isinstance(result, dict):
        raise _bad("the LEAN result file is not a JSON object")
    charts = _key(result, "charts", "Charts")
    if not isinstance(charts, dict):
        raise _bad("the LEAN result file has no charts")
    chart = charts.get(STRATEGY_EQUITY)
    if not isinstance(chart, dict):
        raise _bad('the LEAN result file has no "Strategy Equity" chart')
    series = _key(chart, "series", "Series")
    equity = series.get(EQUITY) if isinstance(series, dict) else None
    if not isinstance(equity, dict):
        raise _bad('the "Strategy Equity" chart has no "Equity" series')
    values = _key(equity, "values", "Values")
    if not isinstance(values, list) or not values:
        raise _bad('the "Equity" series has no values')
    return values


def _number(v) -> float | None:
    """A finite JSON number, or None. Booleans and strings are not numbers."""
    if type(v) not in (int, float):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _point(p, i: int) -> tuple[int, float]:
    """(Unix seconds, equity) of point ``i`` (1-based in messages)."""
    if isinstance(p, list) and len(p) >= 5:
        t, v = p[0], p[4]        # [time, open, high, low, close]
    elif isinstance(p, list) and len(p) == 2:
        t, v = p[0], p[1]        # [time, value]
    elif isinstance(p, dict):
        t, v = _key(p, "x", "X"), _key(p, "y", "Y")   # {"x": time, "y": value}
    else:
        raise _bad(f"equity point {i} is not [time, open, high, low, close], [time, value] "
                   "or {x, y}")
    tf = _number(t)
    if tf is None or tf != int(tf):
        raise _bad(f"equity point {i} has a time that is not a whole number of seconds")
    if not 0 <= tf <= MAX_UNIX_SECONDS:
        raise _bad(f"equity point {i} has a time outside 1970 to 2100",
                   fix="LEAN writes times in Unix seconds; divide milliseconds by 1000.")
    vf = _number(v)
    if vf is None:
        raise _bad(f"equity point {i} has a missing, NaN or non-numeric value")
    return int(tf), vf


def daily_equity(values: list) -> tuple[np.ndarray, np.ndarray]:
    """(UTC day numbers, last equity of each day), oldest first.

    Points are sorted by time (a stable sort, so of two points with the same
    time the later one in the file wins, as in LEAN's BaseSeries.AddPoint).
    """
    pts = [_point(p, i + 1) for i, p in enumerate(values)]
    times = np.array([t for t, _ in pts], dtype=np.int64)
    vals = np.array([v for _, v in pts], dtype=float)
    if np.any(vals <= 0.0):
        raise _bad("the equity curve has zero or negative values")
    order = np.argsort(times, kind="stable")
    times, vals = times[order], vals[order]
    days = times // SECONDS_PER_DAY
    last = np.ones(days.size, dtype=bool)
    last[:-1] = days[1:] != days[:-1]
    return days[last], vals[last]


def returns_from_lean_result(result) -> np.ndarray:
    """Daily returns from a parsed LEAN backtest result (a dict)."""
    days, eq = daily_equity(_equity_values(result))
    if days.size < 2:
        raise _bad("the equity curve covers fewer than 2 days")
    if np.median(np.diff(days)) > 1:
        raise _bad("the equity points are more than a day apart; this looks like a "
                   "resampled curve, not the full <id>.json")
    weekday = (days + 3) % 7          # day 0 (1970-01-01) was a Thursday; Monday = 0
    keep = np.ones(days.size, dtype=bool)
    prev = eq[0]
    for i in range(1, days.size):
        if weekday[i] >= 5 and eq[i] == prev:
            keep[i] = False
        else:
            prev = eq[i]
    eq = eq[keep]
    if eq.size < 2 or np.ptp(eq) == 0.0:
        raise _bad("the equity curve never changes, so there are no returns to check",
                   fix="Check that the backtest placed trades.")
    rets = eq[1:] / eq[:-1] - 1.0
    return as_returns(rets, min_len=3, what="returns from the LEAN equity curve")


def returns_from_lean(path) -> np.ndarray:
    """Daily returns from a LEAN backtest result JSON file at ``path``."""
    return returns_from_lean_result(parse_lean_json(read_lean_bytes(path)))
