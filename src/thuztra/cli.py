# SPDX-License-Identifier: Apache-2.0
"""Command line: ``python -m thuztra check returns.csv --tries N``.

Exit codes: 0 when the checks ran (whatever each check shows), 2 when the
input could not be used. The exit code never encodes check outcomes.
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from ._validate import InputError
from .report import check_report


def _parse_float(cell: str) -> float | None:
    """Float value of a cell, None for text. NaN/inf tokens raise."""
    try:
        v = float(cell)
    except ValueError:
        return None
    if not math.isfinite(v):
        raise InputError("input file has a NaN or infinite value")
    return v


def read_csv_numbers(path: str) -> list[list[float]]:
    """Read a comma-separated file into rows of floats.

    Optional first column of labels (dates): detected when every row after
    the first has a non-numeric first cell. Optional header row: the first
    row is a header only if a cell outside the label column is non-numeric.
    No data row is ever dropped silently; any other non-numeric cell raises.
    """
    try:
        with open(path, encoding="utf-8-sig") as fh:
            raw = [line.strip() for line in fh]
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError("cannot read the input file") from exc
    cells = [[c.strip() for c in line.split(",")] for line in raw if line]
    if not cells:
        raise InputError("input file has no data rows")
    if len({len(r) for r in cells}) != 1:
        raise InputError("input file rows have different numbers of columns")
    # pandas to_csv writes an index: header row starts with an empty cell.
    index_header = len(cells[0]) > 1 and cells[0][0] == ""
    rows = [[_parse_float(c) for c in r] for r in cells[1:]]
    first_row = cells[0]
    body = rows if rows else [[_parse_float(c) for c in first_row]]
    label = index_header or (len(first_row) > 1 and all(r[0] is None for r in body))
    first = 1 if label else 0
    head = [None if c == "" else c for c in first_row[first:]]
    header = index_header or any(c is None or _parse_float(c) is None for c in head)
    if not header:
        rows = [[_parse_float(c) for c in first_row]] + rows
    if not rows:
        raise InputError("input file has no data rows")
    rows = [r[first:] for r in rows]
    if any(v is None for r in rows for v in r):
        raise InputError("input file has a non-numeric value in a data row")
    arr = np.asarray(rows, dtype=float)
    if arr.shape[0] > 2:
        steps = np.diff(arr, axis=0)
        if np.any(np.all(steps == 1.0, axis=0)):
            raise InputError("a column counts up by 1 on every row; it looks like an "
                             "index, not returns")
    return rows


def load_returns_csv(path: str) -> np.ndarray:
    """One column of returns, or two columns (date, return)."""
    rows = read_csv_numbers(path)
    if len(rows[0]) != 1:
        raise InputError("returns file must have one return column "
                         "(optionally after a date column)")
    return np.array([r[0] for r in rows], dtype=float)


def load_matrix_csv(path: str) -> np.ndarray:
    """T x N trial returns: numeric columns, optional header and date column."""
    return np.array(read_csv_numbers(path), dtype=float)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m thuztra",
        description="Run published overfitting checks on a return series. "
                    "Each check is shown on its own.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="run the checks on a returns CSV")
    c.add_argument("returns_csv", help="CSV of per-period returns of the selected strategy")
    c.add_argument("--tries", type=int, required=True,
                   help="how many strategy variants you tried (self-reported, not verified)")
    c.add_argument("--trials-matrix", default=None,
                   help="CSV of all trials' returns, time x trials (for PBO and White)")
    c.add_argument("--sharpe-variance", type=float, default=None,
                   help="variance of the trials' per-period Sharpe ratios (for DSR)")
    c.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    c.add_argument("--n-boot", type=int, default=5000, help="bootstrap samples")
    c.add_argument("--partitions", type=int, default=16, help="CSCV partitions S (even)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        returns = load_returns_csv(args.returns_csv)
        matrix = load_matrix_csv(args.trials_matrix) if args.trials_matrix else None
        if args.tries < 1:
            raise InputError("--tries must be at least 1")
        text = check_report(returns, args.tries, trial_matrix=matrix,
                            var_trial_sharpes=args.sharpe_variance, seed=args.seed,
                            n_boot=args.n_boot, n_partitions=args.partitions)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0
